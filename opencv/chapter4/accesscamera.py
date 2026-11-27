import cv2
import sys

s=0
windowsname = 'camera'

sourcevalue = sys.argv

if len(sourcevalue) > 1:
    s = sourcevalue[1]

source = cv2.VideoCapture(s)

cv2.namedWindow(windowsname, cv2.WINDOW_NORMAL)

while cv2.waitKey(2) != 27:
    hasframe, frame = source.read()

    if hasframe == False:
        print("no frame are avaiable")
        break
    cv2.imshow(windowsname, frame)

source.release()
cv2.destroyWindow(windowsname)

