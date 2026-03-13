import math
import keyinput
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

font = cv2.FONT_HERSHEY_SIMPLEX
TURN_THRESHOLD_DEG = 20
WHEEL_RADIUS = 150

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

def draw_hands(image, hand_landmarks_list, img_w, img_h):
    wrists = []
    for hand_landmarks in hand_landmarks_list:
        pts = [(int(lm.x * img_w), int(lm.y * img_h)) for lm in hand_landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], (255, 255, 255), 2)
        for pt in pts:
            cv2.circle(image, pt, 5, (0, 255, 0), -1)
        wrists.append(list(pts[0]))
    return wrists

def get_angle_deg(co):
    dx = co[1][0] - co[0][0]
    dy = co[1][1] - co[0][1]
    return math.degrees(math.atan2(dy, dx))

def draw_wheel(image, cx, cy, angle_deg):
    r = WHEEL_RADIUS
    cv2.circle(image, (cx, cy), r, (195, 255, 62), 15)
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cv2.line(image, (int(cx+r*cos_a), int(cy+r*sin_a)), (int(cx-r*cos_a), int(cy-r*sin_a)), (195, 255, 62), 20)
    cv2.line(image, (int(cx-r*sin_a), int(cy+r*cos_a)), (int(cx+r*sin_a), int(cy-r*cos_a)), (195, 255, 62), 20)

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue
    img_h, img_w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    co = []
    if result.hand_landmarks:
        co = draw_hands(frame, result.hand_landmarks, img_w, img_h)
    if len(co) == 2:
        co.sort(key=lambda p: p[0])
        cx = int((co[0][0] + co[1][0]) / 2)
        cy = int((co[0][1] + co[1][1]) / 2)
        angle = get_angle_deg(co)
        draw_wheel(frame, cx, cy, angle)
        if angle > TURN_THRESHOLD_DEG:
            action = "Turn left"
            keyinput.release_key('d')
            keyinput.release_key('s')
            keyinput.press_key('w')
            keyinput.press_key('a')
        elif angle < -TURN_THRESHOLD_DEG:
            action = "Turn right"
            keyinput.release_key('a')
            keyinput.release_key('s')
            keyinput.press_key('w')
            keyinput.press_key('d')
        else:
            action = "Keep straight"
            keyinput.release_key('a')
            keyinput.release_key('d')
            keyinput.release_key('s')
            keyinput.press_key('w')
        print(action)
        cv2.putText(frame, action, (50, 50), font, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"angle: {angle:.1f} deg", (50, 85), font, 0.6, (200, 200, 0), 1, cv2.LINE_AA)
    elif len(co) == 1:
        keyinput.release_key('w')
        keyinput.release_key('a')
        keyinput.release_key('d')
        keyinput.press_key('s')
        cv2.putText(frame, "Brake", (50, 50), font, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        for k in ('w', 'a', 's', 'd'):
            keyinput.release_key(k)
        cv2.putText(frame, "No hands", (50, 50), font, 0.9, (100, 100, 255), 2, cv2.LINE_AA)
    cv2.imshow('Virtual Steering', cv2.flip(frame, 1))
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

for k in ('w', 'a', 's', 'd'):
    keyinput.release_key(k)
cap.release()
cv2.destroyAllWindows()
