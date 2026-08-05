float32  x            # fallback: forward in vehicle frame (m)
float32  y            # fallback: left in vehicle frame (m)
float32  width        # bbox width (px)
float32  height       # bbox height (px)
float32  center_u_px  # bbox center u pixel
float32  center_v_px  # bbox center v pixel
float32  base_u_px    # bbox bottom-center u pixel
float32  base_v_px    # bbox bottom-center v pixel
int8     class_id     # 0=cone, 1=obstacle
float32  depth_m      # optical-axis depth (m), NaN if unavailable
