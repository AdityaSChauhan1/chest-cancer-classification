from google.colab import files
files.upload()

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

!pip install -q kaggle

!kaggle datasets download -d mohamedhanyyy/chest-ctscan-images -p /content --unzip

import os

os.listdir('/content/Data')


test_folder = '/content/Data/test'
train_folder = '/content/Data/train'
val_folder = '/content/Data/valid'

test_classes = os.listdir(test_folder)


import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,classification_report
from tensorflow import keras
from keras import Sequential
from keras import layers
from keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, BatchNormalization, Dropout
from keras.optimizers import Adam

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet import preprocess_input
input_shape = (224,224,3)
num_classes = 4

trainGenertor = ImageDataGenerator(
    preprocessing_function = preprocess_input,
    rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        dtype = 'float32'
)


testGenertor = ImageDataGenerator(
    preprocessing_function = preprocess_input,
    dtype = 'float32'
)

train_ds = trainGenertor.flow_from_directory(
    train_folder,
    target_size = (224,224),
    batch_size = 16,
    class_mode = 'categorical'
)

validation_ds = valGenertor.flow_from_directory(
    val_folder,
    target_size = (224,224),
    batch_size = 16,
    class_mode = 'categorical'
)

test_ds = testGenertor.flow_from_directory(
    test_folder,
    target_size = (224,224),
    batch_size = 16,
    class_mode = 'categorical',
    shuffle = False
)

VGG16_model = tf.keras.applications.VGG16(
    include_top = False,
    weights="imagenet",
    input_shape = (224,224,3)
)
for layer in VGG16_model.layers :
  layer.trainable = False



from keras import activations
pretrained_model = Sequential()

pretrained_model= Sequential()
pretrained_model.add(VGG16_model)
pretrained_model.add(BatchNormalization())
pretrained_model.add(MaxPooling2D((2,2)))
pretrained_model.add(Flatten())
pretrained_model.add(Dense(1024,activation = 'relu'))
pretrained_model.add(Dropout(0.3))
pretrained_model.add(Dense(512,activation = 'relu'))
pretrained_model.add(Dropout(0.3))
pretrained_model.add(Dense(256,activation = 'relu'))
pretrained_model.add(Dense(128,activation = 'relu'))
pretrained_model.add(Dense(4,activation = 'softmax'))

pretrained_model.summary()

pretrained_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'], run_eagerly=True)


callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5),
    tf.keras.callbacks.ModelCheckpoint('model.h5',save_best_only=True),
    tf.keras.callbacks.TensorBoard(log_dir='logs')
]


history = pretrained_model.fit(train_ds, epochs = 50, validation_data = validation_ds,verbose = 1)

test_loss, test_accuracy = pretrained_model.evaluate(test_ds,verbose =1)
print(f'Test accuracy: {test_accuracy}')

import seaborn as sns
predictions_prob = pretrained_model.predict(test_ds)
predictions = np.argmax(predictions_prob , axis = 1)
true_label = test_ds.classes
report = classification_report(true_label,predictions)
print(report)

import seaborn as sns
conf_mat = confusion_matrix(true_label,predictions)
sns.heatmap(conf_mat ,fmt='g',annot = True , cmap='Blues' , xticklabels=test_classes , yticklabels = test_classes,)
plt.xlabel('Predictions')
plt.ylabel('True label')
plt.title('Confusion Matrix')
plt.xticks(rotation = 45)
plt.show()

import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], color = 'red', label = 'train')
plt.plot(history.history['val_accuracy'], color = 'blue', label = 'validation')
plt.legend()
plt.show()

plt.plot(history.history['loss'], color = 'red', label = 'train')
plt.plot(history.history['val_loss'], color = 'blue', label = 'validation')
plt.legend()
plt.show()

import cv2
test_img = cv2.imread('/content/Data/test/adenocarcinoma/000118 (5).png')

plt.imshow(test_img)

test_img.shape

test_img = cv2.resize(test_img,(224,224))
test_input = test_img.reshape((1,224,224,3))

predictions = pretrained_model.predict(test_input)

# Get the predicted class index
predicted_class_index = np.argmax(predictions, axis=1)[0]

# Get the predicted class label
predicted_class_label = class_labels[predicted_class_index]

# Plot the image with the predicted class label
plt.imshow(test_img)
plt.title(f'Predicted class: {predicted_class_label}')
plt.axis('off')
plt.show()
