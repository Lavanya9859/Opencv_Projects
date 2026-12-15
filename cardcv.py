from pathlib import Path

import cv2

image_path = Path(__file__).with_name("joker.jpg")
img = cv2.imread(str(image_path))
if img is None:
    raise FileNotFoundError(f"Could not load card image: {image_path}")

# Scale the preview down while preserving the original image proportions.
max_width, max_height = 520, 720
scale = min(max_width / img.shape[1], max_height / img.shape[0], 1.0)
if scale < 1:
    img = cv2.resize(
        img,
        (int(img.shape[1] * scale), int(img.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)
contours, _ = cv2.findContours(
    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)
if not contours:
    raise RuntimeError("No card contour was detected.")

card_contour = max(contours, key=cv2.contourArea)
area = cv2.contourArea(card_contour)
x, y, w, h = cv2.boundingRect(card_contour)

# Inset the outline so it remains visible when the contour touches the image edge.
inset = 8
top_left = (x + inset, y + inset)
bottom_right = (x + w - inset, y + h - inset)
outline_color = (40, 220, 100)
cv2.rectangle(img, top_left, bottom_right, outline_color, 3)

label = f"JOKER CARD | AREA: {area:,.0f} px2"
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.6
text_thickness = 2
(text_width, text_height), baseline = cv2.getTextSize(
    label, font, font_scale, text_thickness
)
label_x = x + inset + 8
label_y = max(text_height + 20, y + inset + text_height + 14)
cv2.rectangle(
    img,
    (label_x - 6, label_y - text_height - 8),
    (label_x + text_width + 6, label_y + baseline + 4),
    outline_color,
    cv2.FILLED,
)
cv2.putText(
    img,
    label,
    (label_x, label_y),
    font,
    font_scale,
    (20, 20, 20),
    text_thickness,
    cv2.LINE_AA,
)

window_name = "Joker Card Detection"
cv2.imshow(window_name, img)
cv2.waitKey(0)
cv2.destroyAllWindows()
