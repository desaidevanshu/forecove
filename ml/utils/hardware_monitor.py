import subprocess
import psutil

def hardware_status():
    vm = psutil.virtual_memory()
    info = {
        "ram_total_gb": round(vm.total / 1024**3, 2),
        "ram_used_gb": round(vm.used / 1024**3, 2),
        "ram_available_gb": round(vm.available / 1024**3, 2),
        "ram_percent": vm.percent,
    }
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10
        )
        info["gpu"] = result.stdout.strip()
    except Exception as exc:
        info["gpu"] = f"unavailable: {exc}"
    return info

if __name__ == "__main__":
    print(hardware_status())
