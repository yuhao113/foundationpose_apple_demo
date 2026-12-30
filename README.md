# 蘋果六維姿態估測（YOLO + FoundationPose）

本專案使用 RealSense RGB-D 攝影機取得彩色及深度影像，透過 YOLO 偵測蘋果，再使用 FoundationPose（FP）估測蘋果的 6D Pose（XYZ 位置及三維旋轉），並進行即時追蹤。

## 1. 環境安裝

請自行下載並依照下列官方專案的說明安裝：

| 項目 | 用途 | 官方連結 |
| --- | --- | --- |
| FoundationPose | 物件姿態估測及追蹤（需安裝相依套件、編譯必要模組及下載官方預訓練權重） | [GitHub](https://github.com/NVlabs/FoundationPose) |
| RealSense SDK | 攝影機驅動、影像擷取及 RealSense Viewer | [GitHub](https://github.com/realsenseai/librealsense) |
| RealSense ROS | 將攝影機彩色及深度影像發布至 ROS | [GitHub（ROS 1）](https://github.com/realsenseai/realsense-ros/tree/ros1-legacy) |

本展示程式使用 ROS 1（Noetic）、NVIDIA GPU/CUDA、Python 及 Ultralytics YOLO。請確認 FoundationPose、rospy、cv_bridge、message_filters、tf 及 YOLO 能在相同 Python 環境中正常載入。原專案使用 Python 3.8 的 FoundationPose Conda 環境，安裝時應注意 ROS Noetic 與 Python 版本的相容性。

## 2. 專案檔案說明

| 檔案 | 用途 |
| --- | --- |
| `foundationpose_tracker_apple_demo.py` | 主要程式，負責 YOLO 偵測、FoundationPose 姿態估測、追蹤及影像顯示。 |
| `foundationpose_apple_demo.launch` | ROS 啟動設定，包含攝影機 Topic、模型路徑及推論參數。 |
| `apple_26l.pt` | 已訓練的 YOLO 蘋果偵測模型。 |
| `apple.obj` | 蘋果的 3D 模型，供 FoundationPose 進行姿態估測。 |

請將 `ros_foundationpose` ROS 套件放入自己的 catkin 工作區，確認檔案位置如下：

```text
ros_foundationpose/
├── scripts/
│   └── foundationpose_tracker_apple_demo.py
├── launch/
│   └── foundationpose_apple_demo.launch
└── data/
    ├── apple_26l.pt
    └── apple/
        └── apple.obj
```

若實際放置位置不同，請修改 launch 中的模型路徑。

## 3. 執行前設定

請先完成 ROS 工作區設定與編譯，並在每個終端機 source 自己工作區的 `devel/setup.bash`。

Python 程式第一行的直譯器路徑須改為自己的 FoundationPose 環境所使用的 Python 路徑。啟用該 Conda 環境後，可使用 `which python3` 查詢。

FoundationPose 原始碼路徑可在執行程式的終端機設定（請改成實際安裝位置）：

```bash
export FOUNDATIONPOSE_SRC="$HOME/FoundationPose"
chmod +x "$(rospack find ros_foundationpose)/scripts/foundationpose_tracker_apple_demo.py"
```

## 4. 啟動程式

### 終端機一：啟動 RealSense 攝影機

```bash
roslaunch realsense2_camera rs_camera.launch align_depth:=true
```

`align_depth:=true` 用來將深度影像對齊彩色影像。

### 終端機二：啟動蘋果姿態估測

```bash
roslaunch ros_foundationpose foundationpose_apple_demo.launch
```

程式啟動後會自動偵測蘋果，成功估測姿態後持續追蹤，並在影像中顯示 3D 外框及 XYZ 座標軸。

- **Q 鍵**：在 RGB 視窗中按 Q，重新進行 YOLO 偵測與 FoundationPose 姿態估測。
- **Ctrl+C**：關閉程式。

此版本僅供基本功能展示，不包含後續 IoU 判斷、尺寸或角度檢查及自動終止追蹤機制。

## 5. 攝影機影像檢查

若需要先確認攝影機是否正常運作，可在未啟動 ROS 相機節點時執行：

```bash
realsense-viewer
```

若已啟動 ROS 相機節點，可使用下列指令查看 ROS 影像：

```bash
rosrun rqt_image_view rqt_image_view
```

可選擇 `/camera/color/image_raw`（彩色影像）與 `/camera/aligned_depth_to_color/image_raw`（對齊後的深度影像）。
