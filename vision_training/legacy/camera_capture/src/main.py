# -*- coding: utf-8 -*-
import cv2
import os
import time


if not os.path.exists('data'):
    os.makedirs('data')
    
cap = cv2.VideoCapture(0)


try:
    while True:
        ret, frame = cap.read()
        if ret:
            timestamp = int(time.time())
            filename = f"data/{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"saved {filename}")
            time.sleep(1)
        if cv2.waitKey(1) == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
