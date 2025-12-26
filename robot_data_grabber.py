import serial, time, os, re, sys

PORT = "/dev/ttyACM0"
BAUD = 115200
OUTDIR = "logs_robot"
os.makedirs(OUTDIR, exist_ok=True)

BEGIN = "===FILE_BEGIN==="
END   = "===FILE_END==="
DONE  = "===FILE_DONE==="
ALL   = "===ALL_DONE==="
NAMEP = "===FILE_NAME==="

def safe_name(n: str) -> str:
    n = n.strip().lstrip("/")  # usuń wiodący /
    n = re.sub(r"[^a-zA-Z0-9._-]", "_", n)
    if not n:
        return "noname.csv"
    return n

ser = serial.Serial(PORT, BAUD, timeout=0.2)
time.sleep(2)  # ESP32 reset po otwarciu portu

# start dump
ser.reset_input_buffer()
ser.write(b"A")
ser.flush()

cur_name = None
cur_lines = []
in_file = False

# timeout "żywy": resetuje się gdy cokolwiek przychodzi
last_rx = time.time()
TIMEOUT_S = 20  # możesz dać więcej, jeśli masz dużo plików

try:
    while True:
        if time.time() - last_rx > TIMEOUT_S:
            raise RuntimeError("Timeout: brak danych z robota (nie dostałem ALL_DONE).")

        raw = ser.readline()
        if not raw:
            continue

        last_rx = time.time()
        line = raw.decode(errors="ignore")

        # nazwa pliku
        if line.startswith(NAMEP):
            cur_name = safe_name(line[len(NAMEP):])
            cur_lines = []
            in_file = False
            continue

        # begin/end treści
        if BEGIN in line:
            in_file = True
            continue

        if END in line:
            in_file = False
            continue

        # koniec pliku => zapisz
        if line.startswith(DONE):
            if cur_name is None:
                # plik bez nazwy? pomiń
                continue
            path = os.path.join(OUTDIR, cur_name)
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.writelines(cur_lines)
            print("Saved", path)
            cur_name = None
            cur_lines = []
            continue

        # koniec całości
        if ALL in line:
            break

        # linie zawartości pliku
        if in_file and cur_name is not None:
            cur_lines.append(line)

finally:
    ser.close()

print("DONE")
