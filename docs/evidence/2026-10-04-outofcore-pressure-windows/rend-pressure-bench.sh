#!/usr/bin/env bash
# Out-of-core A/B: llama.cpp vs Rend engine on Qwen3-4B under real memory
# pressure. Hog = incompressible pages + active touch loop (cannot be
# memory-compressed away and stays in the working set, evicting page cache).
set -u
REND="C:/Users/THIS PC/Desktop/rend/target/release/rend.exe"
MODEL="C:/Users/THIS PC/AppData/Local/Rend/models/Qwen3-4B-Q4_K_M.gguf"
PROMPT="Explain why the sky is blue in one sentence."
TMP="$HOME/AppData/Local/Temp"
OUT="$TMP/rend-pressure"
HOG="$TMP/rend-hog.exe"
HOG_MARK="$TMP/rend-hog-state.txt"
mkdir -p "$OUT"

avail () {
    powershell.exe -NoProfile -Command "(Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue" 2>/dev/null | tr -d '\r'
}

run_one () {
    local tag="$1" engine="$2"; shift 2
    echo "=== $tag ==="
    local t0 t1
    t0=$(date +%s.%N)
    "$REND" ai --engine "$engine" --model "$MODEL" --prompt "$PROMPT" \
        --max-tokens 16 "$@" > "$OUT/$tag.log" 2>&1
    local rc=$?
    t1=$(date +%s.%N)
    echo "rc=$rc wall=$(awk "BEGIN{printf \"%.1f\", $t1-$t0}")s avail_now=$(avail) MiB" | tee "$OUT/$tag.time"
    tail -4 "$OUT/$tag.log"
    echo
}

echo "--- baseline, available $(avail) MiB ---"
run_one "base-llama" external
run_one "base-rend"  rend --budget-mib 128

echo "--- starting hog (target 4096 MiB incompressible+active) ---"
rm -f "$HOG_MARK"
"$HOG" 4096 "$HOG_MARK" &
HOG_PID=$!
# wait until it reports full hold or 60 s
for i in $(seq 1 60); do
    grep -q "held_mib=4096" "$HOG_MARK" 2>/dev/null && break
    sleep 1
done
cat "$HOG_MARK" 2>/dev/null || echo "hog never reported"
sleep 3   # let the memory manager react
echo "available under pressure: $(avail) MiB"

run_one "press-llama" external
run_one "press-rend"  rend --budget-mib 128

echo "--- killing hog ---"
kill $HOG_PID 2>/dev/null
sleep 2
echo "available after: $(avail) MiB"
echo "done; logs in $OUT"
