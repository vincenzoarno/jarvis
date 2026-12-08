import numpy as np
import cv2
img = cv2.imread(r"C:\Users\Patri\Desktop\WhatsApp Image 2026-12-01 at 17.16.48.jpeg",1)
cv2.imshow("Image", img)
k=cv2.waitKey(0)
if k == 27:         # wait for ESC key to exit
    cv2.destroyAllWindows() 
elif k == ord('q'): # wait for 'q' key to save and exit
    cv2.imwrite("saved_image.jpg", img)
    cv2.destroyAllWindows()

print(img.shape)
print(img.size)
print(img.dtype)

print( img[10,100])
cap= cv2.VideoCapture(0)
while (True):
    ret,frame = cap.read()
    if ret==False:
        break
    frame= cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cv2.imshow("frame", frame) 
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()