// Release builds are GUI-only on Windows: no console window behind the app.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod chat_run;
mod commands;
#[cfg(windows)]
mod engine_download;
mod format;
#[cfg(windows)]
mod job;
mod library;
mod model_download;
mod proof_run;
mod store;
mod system;

fn main() {
    // Answers and Proof runs are work the user waits on; keep Windows from
    // throttling them as a background app.
    rend_core::power::run_at_full_speed();
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(app::AppState::load())
        .invoke_handler(tauri::generate_handler![
            commands::snapshot,
            commands::update_settings,
            commands::new_chat,
            commands::select_chat,
            commands::rename_chat,
            commands::delete_chat,
            commands::send,
            commands::stop,
            commands::library,
            commands::use_model,
            commands::delete_model,
            commands::download_model,
            commands::cancel_download,
            commands::install_engine,
            commands::cancel_engine,
            commands::run_proof,
            commands::stop_proof,
            commands::proof_summary,
            commands::save_report,
            commands::structural_check,
            commands::diagnose,
            commands::save_diagnosis,
            commands::launch_app,
            commands::apply_boost,
            commands::import_license,
            commands::open_folder,
            commands::show_in_folder,
            commands::reset_setup,
        ])
        .run(tauri::generate_context!())
        // A console-attached run still sees the reason before the panic.
        .unwrap_or_else(|error| {
            eprintln!("Rend could not start its window: {error}");
            panic!("Rend could not start its window");
        });
}
