import numpy as np
from rknnlite.api import RKNNLite
import cv2

rknn = RKNNLite(verbose=False)
rknn.load_rknn("models/best_n_int8.rknn")
rknn.init_runtime()

img = cv2.imread("images/door_000164.jpg")
print("原图 shape:", img.shape)

img_resized = cv2.resize(img, (640, 640))
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
img_input = np.expand_dims(img_rgb, axis=0)

print("输入 shape:", img_input.shape)
print("输入范围:", img_input.min(), img_input.max())

outputs = rknn.inference(inputs=[img_input])
print("输出 shape:", outputs[0].shape)
print("输出范围:", outputs[0].min(), outputs[0].max())
print("输出均值:", outputs[0].mean())

# 检查是否有检测结果
pred = outputs[0][0]  # [13, 8400]
pred = pred.T  # [8400, 13]
print("预测 shape:", pred.shape)
print("前 5 个 anchor 的前 4 个值 (cx,cy,w,h):", pred[:5, :4])
print("前 5 个 anchor 的类别分数:", pred[:5, 4:])

rknn.release()
