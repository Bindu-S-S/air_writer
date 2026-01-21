import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

COLORS = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
    (255, 255, 255)
]

class AirWriter:
    def __init__(self):
        self.canvas = None
        self.frame_width = 640
        self.frame_height = 480

        self.color_index = 0
        self.brush_thickness = 8
        self.eraser_thickness = 50

        self.prev_point = None
        self.point_history = deque(maxlen=5)
        self.current_mode = "MOVE"

    def count_fingers(self, hand_landmarks):
        tips = [8, 12, 16, 20]
        pip_joints = [6, 10, 14, 18]
        finger_count = 0

        for tip, pip in zip(tips, pip_joints):
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                finger_count += 1

        thumb_tip = hand_landmarks.landmark[4]
        thumb_ip = hand_landmarks.landmark[3]
        thumb_mcp = hand_landmarks.landmark[2]
        pinky_mcp = hand_landmarks.landmark[17]
        is_right_hand = thumb_mcp.x < pinky_mcp.x

        if is_right_hand:
            if thumb_tip.x < thumb_ip.x:
                finger_count += 1
        else:
            if thumb_tip.x > thumb_ip.x:
                finger_count += 1

        return finger_count

    def get_finger_status(self, hand_landmarks):
        INDEX_TIP = 8
        MIDDLE_TIP = 12
        RING_TIP = 16
        PINKY_TIP = 20

        INDEX_PIP = 6
        MIDDLE_PIP = 10
        RING_PIP = 14
        PINKY_PIP = 18

        index_up = hand_landmarks.landmark[INDEX_TIP].y < hand_landmarks.landmark[INDEX_PIP].y
        middle_up = hand_landmarks.landmark[MIDDLE_TIP].y < hand_landmarks.landmark[MIDDLE_PIP].y
        ring_up = hand_landmarks.landmark[RING_TIP].y < hand_landmarks.landmark[RING_PIP].y
        pinky_up = hand_landmarks.landmark[PINKY_TIP].y < hand_landmarks.landmark[PINKY_PIP].y

        return index_up, middle_up, ring_up, pinky_up

    def determine_mode(self, hand_landmarks):
        finger_count = self.count_fingers(hand_landmarks)
        index_up, middle_up, ring_up, pinky_up = self.get_finger_status(hand_landmarks)

        if finger_count >= 4:
            return "ERASE"
        elif index_up and not middle_up and not ring_up and not pinky_up:
            return "DRAW"
        elif index_up and middle_up and not ring_up and not pinky_up:
            return "MOVE"
        else:
            return "MOVE"

    def get_index_finger_pos(self, hand_landmarks, frame_width, frame_height):
        index_tip = hand_landmarks.landmark[8]
        x = int(index_tip.x * frame_width)
        y = int(index_tip.y * frame_height)
        return (x, y)

    def smooth_point(self, point):
        self.point_history.append(point)
        if len(self.point_history) == 0:
            return point

        avg_x = int(sum(p[0] for p in self.point_history) / len(self.point_history))
        avg_y = int(sum(p[1] for p in self.point_history) / len(self.point_history))
        return (avg_x, avg_y)

    def draw_ui(self, frame):
        h, w = frame.shape[:2]

        palette_y = 10
        palette_size = 30
        for i, color in enumerate(COLORS):
            x = 10 + i * (palette_size + 10)
            cv2.rectangle(frame, (x, palette_y), (x + palette_size, palette_y + palette_size), color, -1)
            if i == self.color_index:
                cv2.rectangle(frame, (x - 3, palette_y - 3), (x + palette_size + 3, palette_y + palette_size + 3), (255, 255, 255), 2)

        mode_text = f"Mode: {self.current_mode}"
        mode_color = (0, 255, 0) if self.current_mode == "DRAW" else (0, 255, 255) if self.current_mode == "MOVE" else (0, 0, 255)
        cv2.putText(frame, mode_text, (10, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)

        instructions = [
            "1 Finger - Draw",
            "2 Fingers - Move",
            "All Fingers - Erase"
        ]
        for i, text in enumerate(instructions):
            cv2.putText(frame, text, (10, h - 50 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.putText(frame, "Q:Quit  C:Clear  S:Save  1-7:Colors", (w - 300, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        return frame

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

        ret, frame = cap.read()
        if ret:
            self.frame_height, self.frame_width = frame.shape[:2]

        self.canvas = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)

        print("Air Writing Started!")
        print("Controls:")
        print("  1 Finger (index) - Draw")
        print("  2 Fingers (index + middle) - Move")
        print("  All Fingers - Erase")
        print("\nKeyboard:")
        print("  Q - Quit")
        print("  C - Clear canvas")
        print("  S - Save drawing")
        print("  1-7 - Change color")

        with mp_hands.Hands(
            model_complexity=0,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            max_num_hands=1
        ) as hands:

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False

                results = hands.process(rgb_frame)

                rgb_frame.flags.writeable = True

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style()
                        )

                        self.current_mode = self.determine_mode(hand_landmarks)

                        current_point = self.get_index_finger_pos(hand_landmarks, self.frame_width, self.frame_height)
                        smoothed_point = self.smooth_point(current_point)

                        if self.current_mode == "DRAW":
                            if self.prev_point is not None:
                                cv2.line(self.canvas, self.prev_point, smoothed_point,
                                         COLORS[self.color_index], self.brush_thickness)
                            self.prev_point = smoothed_point
                            cv2.circle(frame, smoothed_point, 10, COLORS[self.color_index], -1)

                        elif self.current_mode == "ERASE":
                            cv2.circle(self.canvas, smoothed_point, self.eraser_thickness, (0, 0, 0), -1)
                            self.prev_point = None
                            cv2.circle(frame, smoothed_point, self.eraser_thickness, (255, 255, 255), 2)

                        elif self.current_mode == "MOVE":
                            self.prev_point = None
                            cv2.circle(frame, smoothed_point, 10, (255, 255, 255), 2)
                else:
                    self.prev_point = None
                    self.point_history.clear()

                gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
                _, mask = cv2.threshold(gray_canvas, 1, 255, cv2.THRESH_BINARY)

                mask_inv = cv2.bitwise_not(mask)
                frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
                canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
                combined = cv2.add(frame_bg, canvas_fg)

                combined = self.draw_ui(combined)

                cv2.imshow('Air Writing - Press Q to Quit', combined)

                key = cv2.waitKey(1) & 0xFF

                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('c') or key == ord('C'):
                    self.canvas = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
                    print("Canvas cleared!")
                elif key == ord('s') or key == ord('S'):
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"air_writing_{timestamp}.png"
                    cv2.imwrite(filename, self.canvas)
                    print(f"Drawing saved as {filename}")
                elif ord('1') <= key <= ord('7'):
                    self.color_index = key - ord('1')
                    print(f"Color changed to index {self.color_index}")

        cap.release()
        cv2.destroyAllWindows()
        print("Air Writing ended. Goodbye!")

if __name__ == "__main__":
    writer = AirWriter()
    writer.run()
