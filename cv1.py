import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# TASK 1: Create a sample image and save it to disk
# =====================================================
# OpenCV stores colors as BGR (Blue, Green, Red), NOT RGB.
img = np.full((400, 400, 3), 230, dtype=np.uint8)        # light-gray background

cv2.rectangle(img, (30, 30), (150, 130), (0, 0, 255), -1)             # red rectangle (-1 = filled)
cv2.circle(img, (280, 90), 55, (0, 200, 0), -1)                       # green circle
triangle = np.array([[80, 330], [160, 200], [240, 330]])
cv2.fillPoly(img, [triangle], (255, 0, 0))                            # blue triangle
cv2.ellipse(img, (310, 290), (65, 35), 0, 0, 360, (0, 220, 255), -1)  # yellow ellipse
cv2.putText(img, "OpenCV", (140, 385), cv2.FONT_HERSHEY_SIMPLEX, 1, (40, 40, 40), 2)

cv2.imwrite("sample.png", img)                            # save to file

# =====================================================
# TASK 2: Read the image and inspect it
# =====================================================
image = cv2.imread("sample.png")                          # returns a NumPy array

print("Shape (height, width, channels):", image.shape)
print("Data type:", image.dtype)
print("Total pixels:", image.size)
print("Pixel at (row=60, col=60) in BGR:", image[60, 60])   # inside the red rectangle

# =====================================================
# TASK 3: Color space conversions
# =====================================================
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)     # needed for matplotlib to show correct colors
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)   # 3 channels -> 1 channel
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)     # Hue, Saturation, Value

print("Gray shape:", gray.shape)

# =====================================================
# TASK 4: Resize, crop, rotate, flip
# =====================================================
resized = cv2.resize(image, (200, 200))                  # new size is (width, height)
cropped = image[20:140, 20:160]                          # slicing: [rows, columns]

(h, w) = image.shape[:2]
center = (w // 2, h // 2)
rotation_matrix = cv2.getRotationMatrix2D(center, 45, 1.0)     # rotate 45 degrees, scale 1.0
rotated = cv2.warpAffine(image, rotation_matrix, (w, h))

flipped = cv2.flip(image, 1)                             # 1 = horizontal, 0 = vertical

print("Resized shape:", resized.shape)
print("Cropped shape:", cropped.shape)

# =====================================================
# TASK 5: Blurring (noise reduction)
# =====================================================
blurred = cv2.GaussianBlur(image, (15, 15), 0)           # kernel size must be odd

# =====================================================
# TASK 6: Thresholding (gray image -> black & white)
# =====================================================
# Pixels above 127 become 255 (white), the rest become 0 (black).
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Otsu's method chooses the best threshold value automatically.
otsu_value, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Otsu automatic threshold value:", otsu_value)

# =====================================================
# TASK 7: Edge detection (Canny)
# =====================================================
edges = cv2.Canny(gray, 100, 200)       # two thresholds: weak edge / strong edge

# =====================================================
# TASK 8: Contours - find, count and box the shapes
# =====================================================
# Make shapes white on black, then find their outlines.
_, shape_mask = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)
contours, _ = cv2.findContours(shape_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

contour_image = image.copy()
shape_count = 0

for contour in contours:
    area = cv2.contourArea(contour)
    if area > 1500:                                      # ignore small things like the text
        shape_count += 1
        x, y, bw, bh = cv2.boundingRect(contour)
        cv2.rectangle(contour_image, (x, y), (x + bw, y + bh), (0, 0, 0), 2)

        # Guess the shape from the number of corners
        perimeter = cv2.arcLength(contour, True)
        corners = len(cv2.approxPolyDP(contour, 0.02 * perimeter, True))
        if corners == 3:
            name = "triangle"
        elif corners == 4:
            name = "rectangle"
        else:
            name = "round"
        cv2.putText(contour_image, name, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        print("Shape", shape_count, ":", name, "| area =", int(area), "| corners =", corners)

print("Total shapes found:", shape_count)

# =====================================================
# TASK 9: Detect a color using an HSV mask (find the red object)
# =====================================================
# Red sits at both ends of the hue scale (0-10 and 170-180), so we use two ranges.
mask1 = cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
mask2 = cv2.inRange(hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
red_mask = mask1 + mask2

red_only = cv2.bitwise_and(image, image, mask=red_mask)      # keep only the red pixels
print("Red pixels found:", cv2.countNonZero(red_mask))

# =====================================================
# TASK 10: Histogram of the gray image
# =====================================================
histogram = cv2.calcHist([gray], [0], None, [256], [0, 256])   # count of pixels for each brightness 0-255

# =====================================================
# SHOW ALL RESULTS in one figure
# =====================================================
titles = ["Original", "Gray", "HSV (as BGR)", "Resized 200x200",
          "Cropped", "Rotated 45", "Flipped", "Gaussian Blur",
          "Binary Threshold", "Otsu Threshold", "Canny Edges", "Contours + Boxes",
          "Red Mask", "Red Only", "Histogram"]

pictures = [rgb, gray, hsv, cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB), cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB), cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB),
            binary, otsu, edges, cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB),
            red_mask, cv2.cvtColor(red_only, cv2.COLOR_BGR2RGB), None]

plt.figure(figsize=(14, 9))
for i in range(len(titles)):
    plt.subplot(3, 5, i + 1)
    if titles[i] == "Histogram":
        plt.plot(histogram)
        plt.xlim([0, 256])
    elif len(pictures[i].shape) == 2:
        plt.imshow(pictures[i], cmap="gray")             # single-channel images need cmap="gray"
        plt.axis("off")
    else:
        plt.imshow(pictures[i])
        plt.axis("off")
    plt.title(titles[i], fontsize=10)

plt.tight_layout()
plt.savefig("opencv_results.png", dpi=100)
plt.show()