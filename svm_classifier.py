import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils import shuffle

from skimage.feature import hog

from tkinter import Tk
from tkinter.filedialog import askopenfilename

IMG_SIZE = 128

train_path = "dataset/train"
test_path = "dataset/test"

X_train = []
y_train = []

X_test = []
y_test = []


def extract_features(image):

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm='L2-Hys'
    )

    return features


def load_images(folder, label, X, y):

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        img = cv2.imread(path)

        if img is None:
            continue

        feat = extract_features(img)

        X.append(feat)
        y.append(label)


print("Loading Training Images...")

load_images(os.path.join(train_path,"cats"),0,X_train,y_train)
load_images(os.path.join(train_path,"dogs"),1,X_train,y_train)

print("Loading Testing Images...")

load_images(os.path.join(test_path,"cats"),0,X_test,y_test)
load_images(os.path.join(test_path,"dogs"),1,X_test,y_test)

X_train=np.array(X_train)
X_test=np.array(X_test)

y_train=np.array(y_train)
y_test=np.array(y_test)

X_train,y_train=shuffle(X_train,y_train,random_state=42)

print("Training Images :",len(X_train))
print("Testing Images :",len(X_test))

scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

print("\nTraining SVM...")

model=SVC(
    kernel='rbf',
    C=10,
    gamma='scale'
)

model.fit(X_train,y_train)

print("Training Completed")

train_pred=model.predict(X_train)

print("Training Accuracy:",accuracy_score(y_train,train_pred))

pred=model.predict(X_test)

acc=accuracy_score(y_test,pred)

print("Testing Accuracy:",acc)

print(classification_report(y_test,pred,target_names=["Cat","Dog"]))

cm=confusion_matrix(y_test,pred)

ConfusionMatrixDisplay(cm,display_labels=["Cat","Dog"]).plot(cmap="Blues")
plt.show()

print("Select Test Image")

root=Tk()
root.withdraw()

image_path=askopenfilename(
    initialdir=test_path,
    filetypes=[("Image","*.jpg *.jpeg *.png")]
)

if image_path:

    original=cv2.imread(image_path)

    feature=extract_features(original)
    feature=scaler.transform([feature])

    prediction=model.predict(feature)

    label="Cat" if prediction[0]==0 else "Dog"

    actual=os.path.basename(os.path.dirname(image_path)).capitalize()

    plt.imshow(cv2.cvtColor(original,cv2.COLOR_BGR2RGB))
    plt.title(f"Actual : {actual}\nPredicted : {label}")
    plt.axis("off")
    plt.show()

    print("Actual :",actual)
    print("Predicted :",label)

else:

    print("No Image Selected")