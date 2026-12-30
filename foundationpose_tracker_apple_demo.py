#!/home/user/anaconda3/envs/foundationpose/bin/python3
# -*- coding: utf-8 -*-

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("ULTRALYTICS_NO_INSTALL", "1")

# 保留原本的 FoundationPose 安裝位置。
FP_SRC = os.environ.get("FOUNDATIONPOSE_SRC", "/home/user/FoundationPose")
sys.path.insert(0, FP_SRC)

import cv2
import message_filters
import numpy as np
import rospy
import tf
import trimesh
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose
from sensor_msgs.msg import CameraInfo, Image
from ultralytics import YOLO
from estimater import (
    FoundationPose, ScorePredictor, PoseRefinePredictor,
    draw_posed_3d_box, draw_xyz_axis, dr,
)


class FoundationPoseTracker:
    def __init__(self):
        self.bridge = CvBridge()
        self.K = None
        self.latest_frame = None
        self.last_frame = None
        self.pose = None
        self.tracking = False
        self.init_requested = True
        self.status = "Waiting for apple detection"
        self.vis = None

        # 模型與參數由 launch 設定。
        det_model = rospy.get_param("~det_model")
        mesh_file = rospy.get_param("~mesh_file")
        debug_dir = rospy.get_param("~debug_dir", "/tmp/fp_debug")
        self.det_conf = float(rospy.get_param("~det_conf", 0.4))
        self.det_imgsz = int(rospy.get_param("~det_imgsz", 640))
        self.det_class = int(rospy.get_param("~det_class", -1))
        self.est_refine_iter = int(rospy.get_param("~est_refine_iter", 5))
        self.track_refine_iter = int(rospy.get_param("~track_refine_iter", 2))
        self.roi_expand = float(rospy.get_param("~roi_expand", 0.001))
        self.camera_tf = rospy.get_param("~camera_tf", "camera_color_optical_frame")
        self.object_name = rospy.get_param("~object_name", "apple")

        for path in (det_model, mesh_file):
            if not os.path.isfile(path):
                raise FileNotFoundError(path)

        rospy.loginfo("Loading YOLO: %s", det_model)
        self.detector = YOLO(det_model)
        rospy.loginfo("Loading FoundationPose: %s", mesh_file)
        os.makedirs(debug_dir, exist_ok=True)
        mesh = trimesh.load(mesh_file)
        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        self.from_origin = np.linalg.inv(to_origin)
        self.bbox = np.stack([-extents / 2, extents / 2], axis=0)
        self.est = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=ScorePredictor(),
            refiner=PoseRefinePredictor(),
            debug_dir=debug_dir,
            debug=0,
            glctx=dr.RasterizeCudaContext(),
        )

        # RGB 與對齊後的深度使用時間同步，避免混用不同影格。
        self.rgb_sub = message_filters.Subscriber(
            rospy.get_param("~image_topic", "/camera/color/image_raw"), Image
        )
        self.depth_sub = message_filters.Subscriber(
            rospy.get_param("~depth_topic", "/camera/aligned_depth_to_color/image_raw"), Image
        )
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], queue_size=5, slop=0.05
        )
        self.sync.registerCallback(self.image_callback)
        self.info_sub = rospy.Subscriber(
            rospy.get_param("~info_topic", "/camera/color/camera_info"),
            CameraInfo, self.info_callback, queue_size=1
        )
        self.pose_pub = rospy.Publisher(self.object_name, Pose, queue_size=1)
        self.tf_broadcaster = tf.TransformBroadcaster()
        rospy.loginfo("Ready. Automatically detecting apple. Focus the RGB window and press Q to reinitialize.")

    def info_callback(self, msg):
        self.K = np.asarray(msg.K, dtype=np.float64).reshape(3, 3)

    def image_callback(self, rgb_msg, depth_msg):
        try:
            bgr = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
            depth = self.bridge.imgmsg_to_cv2(
                depth_msg, desired_encoding="passthrough"
            ).astype(np.float32)
            if depth_msg.encoding.upper() in ("16UC1", "TYPE_16UC1"):
                depth *= 0.001  # RealSense: mm -> m
            elif depth_msg.encoding.upper() != "32FC1":
                rospy.logwarn_throttle(2, "Unsupported depth encoding: %s", depth_msg.encoding)
                return
            depth[~np.isfinite(depth) | (depth <= 0)] = 0
            if depth.shape != bgr.shape[:2]:
                rospy.logwarn_throttle(2, "RGB/depth size differs. Enable align_depth.")
                return
            self.latest_frame = (bgr, depth, rgb_msg.header.stamp)
        except Exception as exc:
            rospy.logwarn_throttle(2, "Image conversion failed: %s", str(exc))

    def initialize(self, bgr, rgb, depth, K):
        # 啟動及按 Q 後執行 YOLO，直到成功初始化。選最高信心的目標。
        self.tracking = False
        self.pose = None
        classes = None if self.det_class < 0 else [self.det_class]
        result = self.detector.predict(
            source=bgr, imgsz=self.det_imgsz, conf=self.det_conf,
            classes=classes, device=0, verbose=False
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            self.status = "Searching for apple | Q: reinitialize"
            return

        scores = result.boxes.conf.cpu().numpy()
        box = result.boxes.xyxy[int(np.argmax(scores))].cpu().numpy()
        x1, y1, x2, y2 = box
        h, w = depth.shape
        dx, dy = (x2 - x1) * self.roi_expand, (y2 - y1) * self.roi_expand
        x1 = max(0, min(w, int(np.floor(x1 - dx))))
        y1 = max(0, min(h, int(np.floor(y1 - dy))))
        x2 = max(0, min(w, int(np.ceil(x2 + dx))))
        y2 = max(0, min(h, int(np.ceil(y2 + dy))))
        mask = np.zeros((h, w), dtype=bool)
        mask[y1:y2, x1:x2] = True
        if not np.any(mask & (depth > 0)):
            self.status = "Waiting for valid depth"
            return

        pose = self.est.register(
            K=K, rgb=rgb, depth=depth, ob_mask=mask,
            iteration=self.est_refine_iter
        )
        if not self.valid_pose(pose):
            self.status = "Initialization failed | retrying"
            return
        self.pose = pose
        self.tracking = True
        self.init_requested = False
        self.status = "Tracking | Q: reinitialize"
        rospy.loginfo("FoundationPose initialization complete.")

    @staticmethod
    def valid_pose(pose):
        return pose is not None and np.shape(pose) == (4, 4) and np.all(np.isfinite(pose))

    def publish_pose(self, stamp):
        t = tuple(float(v) for v in self.pose[:3, 3])
        q = tuple(float(v) for v in tf.transformations.quaternion_from_matrix(self.pose))
        msg = Pose()
        msg.position.x, msg.position.y, msg.position.z = t
        msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = q
        self.pose_pub.publish(msg)
        self.tf_broadcaster.sendTransform(t, q, stamp, self.object_name, self.camera_tf)

    def process_frame(self, frame):
        bgr, depth, stamp = frame
        K = self.K
        self.vis = bgr.copy()
        if K is None or K[0, 0] <= 0 or K[1, 1] <= 0:
            return
        if not self.init_requested and not self.tracking:
            return

        # YOLO 使用 BGR；FoundationPose 使用 RGB。
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            if self.init_requested:
                self.initialize(bgr, rgb, depth, K)
            else:
                # 初始化後只執行 FoundationPose，不再跑 YOLO。
                pose = self.est.track_one(
                    rgb=rgb, depth=depth, K=K,
                    iteration=self.track_refine_iter
                )
                if not self.valid_pose(pose):
                    self.status = "Invalid pose | tracking continues | Q: retry"
                    return
                self.pose = pose
                self.status = "Tracking | Q: reinitialize"
        except Exception as exc:
            rospy.logerr_throttle(2, "FoundationPose/YOLO error: %s", str(exc))
            self.status = ("Tracking error | Q: reinitialize" if self.tracking
                           else "Initialization error | retrying")
            return

        if self.tracking and self.valid_pose(self.pose):
            # 不使用 IoU、尺寸或角度作為停止/重新初始化條件。
            self.publish_pose(stamp)
            center_pose = self.pose @ self.from_origin
            vis = draw_posed_3d_box(
                K, img=rgb.copy(), ob_in_cam=center_pose, bbox=self.bbox
            )
            vis = draw_xyz_axis(
                vis, ob_in_cam=self.pose, scale=0.05, K=K,
                thickness=3, transparency=0, is_input_rgb=True
            )
            self.vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

    def spin(self):
        cv2.namedWindow("RGB", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("RGB", 900, 720)
        try:
            while not rospy.is_shutdown():
                frame = self.latest_frame
                if frame is not None and self.K is not None and (
                    frame is not self.last_frame
                ):
                    self.last_frame = frame
                    self.process_frame(frame)

                vis = self.vis.copy() if self.vis is not None else np.zeros((480, 640, 3), np.uint8)
                text = self.status if frame is not None and self.K is not None else "Waiting for RGB-D and CameraInfo"
                cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 255, 0) if self.tracking else (0, 255, 255), 2)
                cv2.imshow("RGB", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    self.init_requested = True
                    self.tracking = False
                    self.pose = None
                    self.vis = frame[0].copy() if frame is not None else None
                    self.status = "Reinitializing"
                rospy.sleep(0.005)
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    rospy.init_node("foundationpose_tracker")
    try:
        FoundationPoseTracker().spin()
    except rospy.ROSInterruptException:
        pass
