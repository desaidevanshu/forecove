import subprocess
from catboost import CatBoostRegressor

def main():
    try:
        p = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
        print(p.stdout)
    except Exception as e:
        print("NVIDIA driver/GPU query unavailable:", e)
        return
    try:
        model = CatBoostRegressor(iterations=5, depth=4, task_type="GPU",
                                  devices="0", verbose=False,
                                  allow_writing_files=False)
        model.fit([[1, 2], [2, 3], [3, 4], [4, 5]], [2, 3, 4, 5])
        print("CatBoost GPU smoke test passed.")
    except Exception as e:
        print("CatBoost GPU smoke test failed; use CPU fallback:", repr(e))

if __name__ == "__main__":
    main()
