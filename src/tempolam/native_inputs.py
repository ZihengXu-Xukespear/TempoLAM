"""Three-camera XR-1 input preparation shared by training and deployment."""
from PIL import Image


ROBOCASA_CAMERAS = (
    ("video.robot0_agentview_left", "Left camera: "),
    ("video.robot0_agentview_right", "\nRight camera: "),
    ("video.robot0_eye_in_hand", "\nWrist camera: "),
)
ROBOCASA_CROP_RATIO = 0.95
ROBOCASA_REFERENCE = "0dd7aef8dc87296246aae812a1f59ccb708e5546"


def camera_layout(robot_type, keys):
    keys = tuple(keys)
    if len(keys) != 3 or len(set(keys)) != 3:
        raise ValueError("XR-1 requires three distinct camera streams")
    if robot_type == "robocasa365":
        if set(keys) != {key for key, _ in ROBOCASA_CAMERAS}:
            raise ValueError("RoboCasa requires left, right, and eye-in-hand physical camera keys")
        return ROBOCASA_CAMERAS
    return tuple((key, key + ": ") for key in keys)


def robocasa_frame(frame):
    width, height = frame.size
    cw, ch = (max(1, int(size * ROBOCASA_CROP_RATIO)) for size in frame.size)
    x, y = (width - cw) // 2, (height - ch) // 2
    return frame.crop((x, y, x + cw, y + ch)).resize(frame.size, Image.Resampling.BILINEAR)


def native_messages(videos, instruction, robot_type):
    content = []
    is_robocasa = robot_type == "robocasa365"
    for key, label in camera_layout(robot_type, videos):
        frames = [im if isinstance(im, Image.Image) else Image.fromarray(im) for im in videos[key]]
        if len(frames) != 4:
            raise ValueError("XR-1 native history requires four frames per camera")
        if is_robocasa:
            frames = [robocasa_frame(im) for im in frames]
        content.extend([{"type":"text","text":label},{"type":"video","video":frames}])
    instruction_prefix = "\n\n" if is_robocasa else "\n"
    content.append({"type":"text","text":instruction_prefix+"Generate robot actions for the task:\n"+instruction+" /no_cot"})
    return [{"role":"user","content":content},
            {"role":"assistant","content":[{"type":"text","text":"<cot></cot>"}]}]


def native_input_recipe(robot_type, keys, explicit_observations, legacy_stride):
    layout = camera_layout(robot_type, keys)
    recipe = {"robot_type":robot_type,"camera_keys":[key for key, _ in layout],
              "camera_labels":[label for _, label in layout],"history_frames":4,
              "history_source":"observation_indices" if explicit_observations else "legacy_dense_stride"}
    if not explicit_observations:
        recipe["history_stride"] = legacy_stride
    if robot_type == "robocasa365":
        recipe.update(reference_revision=ROBOCASA_REFERENCE, center_crop_ratio=ROBOCASA_CROP_RATIO,
                      restore_input_size="PIL bilinear")
    return recipe
