from mtcnn import MTCNN
from mtcnn.utils.images import load_image
from mtcnn.utils.plotting import plot
import matplotlib.pyplot as plt

# Load the image
image = load_image("./faces_database/euesami.jpg")

# Initialize MTCNN detector
mtcnn = MTCNN(device="CPU:0")

# Detect faces and landmarks
result = mtcnn.detect_faces(image, threshold_onet=0.85)
print(result)

# Plot the results
plt.imshow(plot(image, result))
plt.show()