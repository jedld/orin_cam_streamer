import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/joseph/camera_streamer/orin_cam_web/install/orin_cam_web'
