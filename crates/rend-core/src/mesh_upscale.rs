//! Bilinear heightfield upscale for a displacement grid.
//!
//! The windowed path keeps two source rows and one output row resident and
//! writes the rest to disk. It can also stream a binary STL. This is a mesh
//! product under an owner budget, not a viewport frame-time or render result.
use crate::budget::{BudgetTracker, Material, MemoryPlane};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

const MAGIC: &[u8; 8] = b"RENDHGT1";
const HEADER_LEN: u64 = 20;
const MAX_INPUT_DIM: usize = 8_192;
const MAX_FACTOR: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridInfo {
    pub width: usize,
    pub height: usize,
    pub data_bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UpscaleReport {
    pub out_width: usize,
    pub out_height: usize,
    pub output_height_bytes: u64,
    pub stl_triangles: u64,
    pub peak_owned_bytes: u64,
    pub elapsed_secs: f64,
    pub jobs: usize,
    pub resident: &'static str,
    pub factor: usize,
}

pub struct UpscaleRequest<'a> {
    pub input: &'a Path,
    pub output: Option<&'a Path>,
    pub stl: Option<&'a Path>,
    pub factor: usize,
    pub full_resident: bool,
    pub jobs: usize,
    pub budget_bytes: u64,
}

pub fn generate(path: &Path, width: usize, height: usize) -> Result<(), String> {
    if !(1..=MAX_INPUT_DIM).contains(&width) || !(1..=MAX_INPUT_DIM).contains(&height) {
        return Err(format!("grid dimensions must be 1..={MAX_INPUT_DIM}"));
    }
    let mut file = create_regular(path)?;
    write_header(&mut file, width, height)?;
    let mut row = vec![0_u8; width * 4];
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 / width.max(1) as f32;
            let fy = y as f32 / height.max(1) as f32;
            let height = (fx * std::f32::consts::TAU).sin() * (fy * std::f32::consts::TAU).cos();
            row[x * 4..x * 4 + 4].copy_from_slice(&height.to_le_bytes());
        }
        file.write_all(&row)
            .map_err(|error| format!("heightfield write failed: {error}"))?;
    }
    Ok(())
}

pub fn read_info(path: &Path) -> Result<GridInfo, String> {
    let (width, height, _file) = open_grid(path)?;
    let data_bytes = (width as u64)
        .checked_mul(height as u64)
        .and_then(|cells| cells.checked_mul(4))
        .ok_or("grid size overflow")?;
    Ok(GridInfo {
        width,
        height,
        data_bytes,
    })
}

pub fn upscale(request: &UpscaleRequest<'_>) -> Result<UpscaleReport, String> {
    if request.output.is_none() && request.stl.is_none() {
        return Err("provide --output and/or --stl".into());
    }
    if !(2..=MAX_FACTOR).contains(&request.factor) {
        return Err(format!("factor must be 2..={MAX_FACTOR}"));
    }
    let (width, height, mut input) = open_grid(request.input)?;
    let out_width = output_dim(width, request.factor)?;
    let out_height = output_dim(height, request.factor)?;
    // Per-row worker startup was slower than the bilinear work on grids that
    // fit this tool's input limit. Keep one worker unless a single output row
    // is wide enough for the split to pay for itself.
    let jobs = if out_width >= 16_384 {
        request.jobs.clamp(1, 8)
    } else {
        1
    };
    let tracker = BudgetTracker::new(MemoryPlane::Dram, request.budget_bytes)
        .map_err(|error| format!("invalid budget: {error:?}"))?;
    let started = Instant::now();
    let (stl_triangles, output_height_bytes) = if request.full_resident {
        upscale_full(
            &mut input, &tracker, width, height, out_width, out_height, request, jobs,
        )?
    } else {
        upscale_window(
            &mut input, &tracker, width, height, out_width, out_height, request, jobs,
        )?
    };
    Ok(UpscaleReport {
        out_width,
        out_height,
        output_height_bytes,
        stl_triangles,
        peak_owned_bytes: tracker.peak(),
        elapsed_secs: started.elapsed().as_secs_f64(),
        jobs,
        resident: if request.full_resident {
            "full"
        } else {
            "window"
        },
        factor: request.factor,
    })
}

#[allow(clippy::too_many_arguments)]
fn upscale_window(
    input: &mut File,
    tracker: &BudgetTracker,
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
    request: &UpscaleRequest<'_>,
    jobs: usize,
) -> Result<(u64, u64), String> {
    let row_bytes = width.checked_mul(4).ok_or("row overflow")? as u64;
    let out_row_bytes = out_width.checked_mul(4).ok_or("output row overflow")? as u64;
    let mut slots = 2;
    if request.stl.is_some() {
        slots += 1;
    }
    let _rows = tracker
        .try_admit(Material::Weights, row_bytes.saturating_mul(2))
        .map_err(|error| format!("source-window admission rejected: {error:?}"))?;
    let _output = tracker
        .try_admit(
            Material::Activations,
            out_row_bytes.saturating_mul(slots as u64),
        )
        .map_err(|error| format!("output-row admission rejected: {error:?}"))?;
    let mut hold0 = vec![0_f32; width];
    let mut hold1 = vec![0_f32; width];
    let mut loaded0 = None;
    let mut loaded1 = None;
    let mut current = vec![0_f32; out_width];
    let mut previous = vec![0_f32; out_width];
    let mut height_out = request.output.map(create_regular).transpose()?;
    if let Some(file) = height_out.as_mut() {
        write_header(file, out_width, out_height)?;
    }
    let triangles = stl_count(out_width, out_height, request.stl.is_some())?;
    let mut stl = open_stl(request.stl, triangles)?;
    for y in 0..out_height {
        let (y0, y1, ty) = axis(y, out_height, height);
        if loaded0 != Some(y0) {
            read_row(input, width, y0, &mut hold0)?;
            loaded0 = Some(y0);
        }
        if loaded1 != Some(y1) {
            if y1 == y0 {
                hold1.copy_from_slice(&hold0);
            } else {
                read_row(input, width, y1, &mut hold1)?;
            }
            loaded1 = Some(y1);
        }
        fill_row(&mut current, &hold0, &hold1, ty, width, out_width, jobs);
        if let Some(file) = height_out.as_mut() {
            write_f32_row(file, &current)?;
        }
        if let Some(file) = stl.as_mut() {
            if y > 0 {
                write_stl_strip(file, y - 1, &previous, &current)?;
            }
            previous.copy_from_slice(&current);
        }
    }
    if let Some(file) = height_out.as_mut() {
        file.flush()
            .map_err(|error| format!("heightfield flush failed: {error}"))?;
    }
    if let Some(file) = stl.as_mut() {
        file.flush()
            .map_err(|error| format!("STL flush failed: {error}"))?;
    }
    let output_height_bytes = if request.output.is_some() {
        HEADER_LEN
            + (out_width as u64)
                .checked_mul(out_height as u64)
                .and_then(|cells| cells.checked_mul(4))
                .ok_or("output size overflow")?
    } else {
        0
    };
    Ok((triangles, output_height_bytes))
}

#[allow(clippy::too_many_arguments)]
fn upscale_full(
    input: &mut File,
    tracker: &BudgetTracker,
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
    request: &UpscaleRequest<'_>,
    jobs: usize,
) -> Result<(u64, u64), String> {
    let cells = (width as u64)
        .checked_mul(height as u64)
        .ok_or("input size overflow")?;
    let out_cells = (out_width as u64)
        .checked_mul(out_height as u64)
        .ok_or("output size overflow")?;
    let _input_lease = tracker
        .try_admit(Material::Weights, cells.saturating_mul(4))
        .map_err(|error| format!("full input admission rejected: {error:?}"))?;
    let _output_lease = tracker
        .try_admit(Material::Activations, out_cells.saturating_mul(4))
        .map_err(|error| format!("full output admission rejected: {error:?}"))?;
    let mut samples = vec![0_f32; cells as usize];
    read_f32_exact(input, &mut samples)?;
    let mut output = vec![0_f32; out_cells as usize];
    for y in 0..out_height {
        let (y0, y1, ty) = axis(y, out_height, height);
        let row0 = &samples[y0 * width..(y0 + 1) * width];
        let row1 = &samples[y1 * width..(y1 + 1) * width];
        let start = y * out_width;
        fill_row(
            &mut output[start..start + out_width],
            row0,
            row1,
            ty,
            width,
            out_width,
            jobs,
        );
    }
    if let Some(path) = request.output {
        let mut file = create_regular(path)?;
        write_header(&mut file, out_width, out_height)?;
        for row in output.chunks_exact(out_width) {
            write_f32_row(&mut file, row)?;
        }
        file.flush()
            .map_err(|error| format!("heightfield flush failed: {error}"))?;
    }
    let triangles = stl_count(out_width, out_height, request.stl.is_some())?;
    if let Some(path) = request.stl {
        let mut file = open_stl(Some(path), triangles)?.expect("stl requested");
        for y in 0..out_height.saturating_sub(1) {
            let upper = &output[y * out_width..(y + 1) * out_width];
            let lower = &output[(y + 1) * out_width..(y + 2) * out_width];
            write_stl_strip(&mut file, y, upper, lower)?;
        }
        file.flush()
            .map_err(|error| format!("STL flush failed: {error}"))?;
    }
    let output_height_bytes = if request.output.is_some() {
        HEADER_LEN + out_cells * 4
    } else {
        0
    };
    Ok((triangles, output_height_bytes))
}

fn fill_row(
    dst: &mut [f32],
    row0: &[f32],
    row1: &[f32],
    ty: f32,
    src_width: usize,
    out_width: usize,
    jobs: usize,
) {
    let workers = jobs.min(dst.len()).max(1);
    if workers == 1 {
        fill_span(dst, 0, row0, row1, ty, src_width, out_width);
        return;
    }
    let span = dst.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for (index, chunk) in dst.chunks_mut(span).enumerate() {
            let start = index * span;
            scope.spawn(move || {
                fill_span(chunk, start, row0, row1, ty, src_width, out_width);
            });
        }
    });
}

fn fill_span(
    dst: &mut [f32],
    x0_out: usize,
    row0: &[f32],
    row1: &[f32],
    ty: f32,
    src_width: usize,
    out_width: usize,
) {
    for (offset, pixel) in dst.iter_mut().enumerate() {
        let (sx0, sx1, tx) = axis(x0_out + offset, out_width, src_width);
        let top = lerp(row0[sx0], row0[sx1], tx);
        let bottom = lerp(row1[sx0], row1[sx1], tx);
        *pixel = lerp(top, bottom, ty);
    }
}

fn axis(index: usize, out_len: usize, src_len: usize) -> (usize, usize, f32) {
    if src_len <= 1 || out_len <= 1 {
        return (0, 0, 0.0);
    }
    let pos = index as f32 * (src_len - 1) as f32 / (out_len - 1) as f32;
    let i0 = (pos.floor() as usize).min(src_len - 1);
    let i1 = (i0 + 1).min(src_len - 1);
    let t = if i0 == i1 { 0.0 } else { pos - i0 as f32 };
    (i0, i1, t)
}

fn lerp(left: f32, right: f32, t: f32) -> f32 {
    left + (right - left) * t
}

fn output_dim(src: usize, factor: usize) -> Result<usize, String> {
    factor
        .checked_mul(src - 1)
        .and_then(|grown| grown.checked_add(1))
        .ok_or_else(|| "upscaled dimension overflow".to_string())
}

fn open_grid(path: &Path) -> Result<(usize, usize, File), String> {
    let mut file = open_regular(path)?;
    let mut header = [0_u8; 20];
    file.read_exact(&mut header)
        .map_err(|error| format!("heightfield header read failed: {error}"))?;
    if &header[0..8] != MAGIC {
        return Err("not a RENDHGT1 heightfield".into());
    }
    let width = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    let height = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    if !(1..=MAX_INPUT_DIM).contains(&width) || !(1..=MAX_INPUT_DIM).contains(&height) {
        return Err(format!("grid dimensions must be 1..={MAX_INPUT_DIM}"));
    }
    let data_bytes = (width as u64) * (height as u64) * 4;
    let len = file
        .metadata()
        .map_err(|error| format!("heightfield metadata failed: {error}"))?
        .len();
    if len != HEADER_LEN + data_bytes {
        return Err("heightfield length does not match its header".into());
    }
    Ok((width, height, file))
}

fn read_row(file: &mut File, width: usize, y: usize, dest: &mut [f32]) -> Result<(), String> {
    let offset = HEADER_LEN + (y as u64) * (width as u64) * 4;
    file.seek(SeekFrom::Start(offset))
        .map_err(|error| format!("heightfield seek failed: {error}"))?;
    read_f32_exact(file, dest)
}

fn read_f32_exact(file: &mut File, dest: &mut [f32]) -> Result<(), String> {
    let mut bytes = vec![0_u8; dest.len() * 4];
    file.read_exact(&mut bytes)
        .map_err(|error| format!("heightfield read failed: {error}"))?;
    let (chunks, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err("heightfield length is not a whole number of samples".into());
    }
    for (pixel, chunk) in dest.iter_mut().zip(chunks) {
        *pixel = f32::from_le_bytes(*chunk);
    }
    Ok(())
}

fn write_header(file: &mut File, width: usize, height: usize) -> Result<(), String> {
    let mut header = [0_u8; 20];
    header[0..8].copy_from_slice(MAGIC);
    header[8..12].copy_from_slice(&(width as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(height as u32).to_le_bytes());
    file.write_all(&header)
        .map_err(|error| format!("heightfield header write failed: {error}"))
}

fn write_f32_row(file: &mut File, row: &[f32]) -> Result<(), String> {
    let mut bytes = vec![0_u8; row.len() * 4];
    let (chunks, _) = bytes.as_chunks_mut::<4>();
    for (pixel, chunk) in row.iter().zip(chunks) {
        *chunk = pixel.to_le_bytes();
    }
    file.write_all(&bytes)
        .map_err(|error| format!("heightfield row write failed: {error}"))
}

fn stl_count(out_width: usize, out_height: usize, enabled: bool) -> Result<u64, String> {
    if !enabled {
        return Ok(0);
    }
    let quads = (out_width as u64)
        .checked_sub(1)
        .and_then(|width| width.checked_mul((out_height as u64).saturating_sub(1)))
        .ok_or("STL quad count overflow")?;
    quads
        .checked_mul(2)
        .filter(|count| *count <= u64::from(u32::MAX))
        .ok_or_else(|| "STL triangle count does not fit the binary header".to_string())
}

fn open_stl(path: Option<&Path>, triangles: u64) -> Result<Option<BufWriter<File>>, String> {
    let Some(path) = path else {
        return Ok(None);
    };
    let mut file = BufWriter::new(create_regular(path)?);
    file.write_all(&[0_u8; 80])
        .and_then(|()| file.write_all(&(triangles as u32).to_le_bytes()))
        .map_err(|error| format!("STL header write failed: {error}"))?;
    Ok(Some(file))
}

fn write_stl_strip(
    file: &mut BufWriter<File>,
    y: usize,
    upper: &[f32],
    lower: &[f32],
) -> Result<(), String> {
    for x in 0..upper.len().saturating_sub(1) {
        let a = vertex(x, y, upper[x]);
        let b = vertex(x + 1, y, upper[x + 1]);
        let c = vertex(x, y + 1, lower[x]);
        let d = vertex(x + 1, y + 1, lower[x + 1]);
        write_triangle(file, a, b, c)?;
        write_triangle(file, b, d, c)?;
    }
    Ok(())
}

fn vertex(x: usize, y: usize, z: f32) -> [f32; 3] {
    [x as f32, y as f32, z]
}

fn write_triangle(
    file: &mut BufWriter<File>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> Result<(), String> {
    let mut record = [0_u8; 50];
    let normal = normal(a, b, c);
    write_f32_3(&mut record[0..12], normal);
    write_f32_3(&mut record[12..24], a);
    write_f32_3(&mut record[24..36], b);
    write_f32_3(&mut record[36..48], c);
    file.write_all(&record)
        .map_err(|error| format!("STL triangle write failed: {error}"))
}

fn write_f32_3(dest: &mut [u8], value: [f32; 3]) {
    let (slots, _) = dest.as_chunks_mut::<4>();
    for (slot, lane) in slots.iter_mut().zip(value) {
        *slot = lane.to_le_bytes();
    }
}

fn normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ux = b[0] - a[0];
    let uy = b[1] - a[1];
    let uz = b[2] - a[2];
    let vx = c[0] - a[0];
    let vy = c[1] - a[1];
    let vz = c[2] - a[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len == 0.0 {
        [0.0, 0.0, 1.0]
    } else {
        [nx / len, ny / len, nz / len]
    }
}

fn open_regular(path: &Path) -> Result<File, String> {
    let meta =
        fs::symlink_metadata(path).map_err(|error| format!("open {}: {error}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("{} must be a regular file", path.display()));
    }
    File::open(path).map_err(|error| format!("open {}: {error}", path.display()))
}

fn create_regular(path: &Path) -> Result<File, String> {
    if path.exists() {
        let meta = fs::symlink_metadata(path)
            .map_err(|error| format!("create {}: {error}", path.display()))?;
        if !meta.file_type().is_file() {
            return Err(format!("{} must be a regular file", path.display()));
        }
    } else if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("create {}: {error}", parent.display()))?;
        }
    }
    File::create(path).map_err(|error| format!("create {}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "rend-mesh-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn window_matches_full_grid_and_keeps_corners() {
        let dir = temp_dir("match");
        let input = dir.join("in.hgt");
        generate(&input, 8, 8).unwrap();
        let output_window = dir.join("window.hgt");
        let output_full = dir.join("full.hgt");
        let stl = dir.join("mesh.stl");
        let window = upscale(&UpscaleRequest {
            input: &input,
            output: Some(&output_window),
            stl: Some(&stl),
            factor: 2,
            full_resident: false,
            jobs: 2,
            budget_bytes: 1024 * 1024,
        })
        .unwrap();
        let full = upscale(&UpscaleRequest {
            input: &input,
            output: Some(&output_full),
            stl: None,
            factor: 2,
            full_resident: true,
            jobs: 1,
            budget_bytes: 1024 * 1024,
        })
        .unwrap();
        assert_eq!((window.out_width, window.out_height), (15, 15));
        assert_eq!(
            fs::read(&output_window).unwrap(),
            fs::read(&output_full).unwrap()
        );
        assert!(
            window.peak_owned_bytes < full.peak_owned_bytes,
            "window {} full {}",
            window.peak_owned_bytes,
            full.peak_owned_bytes
        );
        assert_eq!(window.stl_triangles, 2 * 14 * 14);
        let mesh = fs::read(&stl).unwrap();
        assert_eq!(u32::from_le_bytes(mesh[80..84].try_into().unwrap()), 392);
        assert_eq!(mesh.len(), 84 + 392 * 50);
        let info = read_info(&output_window).unwrap();
        assert_eq!(info.width, 15);
        let samples = fs::read(&output_window).unwrap();
        let first = f32::from_le_bytes(samples[20..24].try_into().unwrap());
        let source = fs::read(&input).unwrap();
        let source_first = f32::from_le_bytes(source[20..24].try_into().unwrap());
        assert_eq!(first.to_bits(), source_first.to_bits());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn tight_budget_rejects_before_a_full_output() {
        let dir = temp_dir("budget");
        let input = dir.join("in.hgt");
        generate(&input, 8, 8).unwrap();
        let output = dir.join("out.hgt");
        let error = upscale(&UpscaleRequest {
            input: &input,
            output: Some(&output),
            stl: None,
            factor: 2,
            full_resident: false,
            jobs: 1,
            budget_bytes: 16,
        })
        .unwrap_err();
        assert!(error.contains("admission rejected"), "{error}");
        assert!(!output.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_a_truncated_heightfield() {
        let dir = temp_dir("bad");
        let input = dir.join("bad.hgt");
        fs::write(&input, b"RENDHGT1").unwrap();
        assert!(read_info(&input).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
