from pathlib import Path

from rknn.api import RKNN


ONNX_PATH = Path("runs/segment/runs/segment/road_yolov8m_seg/weights/best.onnx")
RKNN_PATH = Path("runs/segment/runs/segment/road_yolov8m_seg/weights/best_rk3588.rknn")
TARGET_PLATFORM = "rk3588"


def main():
    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"ONNX not found: {ONNX_PATH}")

    rknn = RKNN(verbose=True)

    print("--> Config RKNN")
    ret = rknn.config(
        target_platform=TARGET_PLATFORM,
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        optimization_level=3,
    )
    if ret != 0:
        raise RuntimeError(f"rknn.config failed: {ret}")

    print("--> Load ONNX")
    ret = rknn.load_onnx(model=str(ONNX_PATH))
    if ret != 0:
        raise RuntimeError(f"rknn.load_onnx failed: {ret}")

    print("--> Build RKNN")
    # No quantization here first; add dataset=... and do_quantization=True later if needed.
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError(f"rknn.build failed: {ret}")

    print("--> Export RKNN")
    ret = rknn.export_rknn(str(RKNN_PATH))
    if ret != 0:
        raise RuntimeError(f"rknn.export_rknn failed: {ret}")

    print(f"RKNN exported: {RKNN_PATH}")
    rknn.release()


if __name__ == "__main__":
    main()
