"""Day 2 - single-label (softmax) generators with the augmentation from the report:
flip, small rotation, brightness change. Validation/test only get rescaling."""
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import DATA_DIR, IMG_SIZE, BATCH, SEED

train_datagen = ImageDataGenerator(rescale=1. / 255, horizontal_flip=True, vertical_flip=True,
                                   rotation_range=15, brightness_range=(0.8, 1.2))
plain_datagen = ImageDataGenerator(rescale=1. / 255)

train_gen = train_datagen.flow_from_directory(DATA_DIR + r'/train', target_size=IMG_SIZE, batch_size=BATCH,
                                              class_mode='categorical', seed=SEED)
val_gen = plain_datagen.flow_from_directory(DATA_DIR + r'/val', target_size=IMG_SIZE, batch_size=BATCH,
                                            class_mode='categorical')
test_gen = plain_datagen.flow_from_directory(DATA_DIR + r'/test', target_size=IMG_SIZE, batch_size=BATCH,
                                             class_mode='categorical', shuffle=False)
print("Classes detected:", train_gen.class_indices)
