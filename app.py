#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import gradio as gr
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    Conv2D,
    Conv3D,
    Dense,
    Flatten,
    Dropout,
    SimpleRNN,
    LSTM,
    MaxPooling1D,
    MaxPooling2D,
    MaxPooling3D,
    GlobalAveragePooling2D
)

from tensorflow.keras.optimizers import Adam, SGD, RMSprop

from tensorflow.keras.utils import to_categorical

from tensorflow.keras.applications import (
    ResNet50,
    DenseNet121,
    EfficientNetB0,
    MobileNetV2
)

# ============================================================
# GLOBAL VARIABLES
# ============================================================

global_hsi = None
global_gt = None
global_pca_hsi = None

# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(hsi_file, gt_file):

    global global_hsi
    global global_gt

    hsi_mat = sio.loadmat(hsi_file.name)
    gt_mat = sio.loadmat(gt_file.name)

    hsi_key = [k for k in hsi_mat.keys() if not k.startswith('__')][0]
    gt_key = [k for k in gt_mat.keys() if not k.startswith('__')][0]

    global_hsi = hsi_mat[hsi_key]
    global_gt = gt_mat[gt_key]

    rows, cols, bands = global_hsi.shape

    info = (
        f"Dataset Loaded Successfully\n\n"
        f"Rows : {rows}\n"
        f"Cols : {cols}\n"
        f"Bands : {bands}\n"
        f"Classes : {len(np.unique(global_gt))-1}"
    )

    return info

# ============================================================
# PCA
# ============================================================

def apply_pca(n_components):

    global global_hsi
    global global_pca_hsi

    rows, cols, bands = global_hsi.shape

    X = global_hsi.reshape(-1, bands)

    pca = PCA(n_components=n_components)

    X_pca = pca.fit_transform(X)

    global_pca_hsi = X_pca.reshape(
        rows,
        cols,
        n_components
    )

    return f"PCA Applied Successfully\nReduced Bands = {n_components}"

# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
        model_name,
        train_percent,
        epochs,
        batch_size,
        optimizer_name,
        learning_rate,
        verbose_value
):

    global global_pca_hsi
    global global_gt

    hsi = global_pca_hsi
    gt = global_gt

    rows, cols, bands = hsi.shape

    # ========================================================
    # PREPARE DATA
    # ========================================================

    X = hsi.reshape(-1, bands)

    y = gt.reshape(-1)

    mask = y > 0

    X = X[mask]
    y = y[mask]

    y = y - 1

    # ========================================================
    # NORMALIZATION
    # ========================================================

    scaler = StandardScaler()

    X = scaler.fit_transform(X)

    # ========================================================
    # TRAIN TEST SPLIT
    # ========================================================

    train_size = train_percent / 100

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=42,
        stratify=y
    )

    num_classes = len(np.unique(y))

    y_train_cat = to_categorical(
        y_train,
        num_classes
    )

    # ========================================================
    # INPUT SHAPES
    # ========================================================

    if model_name in ["1D CNN", "RNN", "LSTM"]:

        X_train_model = X_train.reshape(
            X_train.shape[0],
            bands,
            1
        )

        X_test_model = X_test.reshape(
            X_test.shape[0],
            bands,
            1
        )

    elif model_name in [

        "2D CNN",
        "ResNet50",
        "DenseNet121",
        "EfficientNetB0",
        "MobileNetV2"

    ]:

        size = 32

        total = size * size

        padding = total - bands

        if padding < 0:

            X_train = X_train[:, :total]
            X_test = X_test[:, :total]

            padding = 0

        X_train_pad = np.pad(
            X_train,
            ((0,0),(0,padding))
        )

        X_test_pad = np.pad(
            X_test,
            ((0,0),(0,padding))
        )

        X_train_model = X_train_pad.reshape(
            X_train.shape[0],
            size,
            size,
            1
        )

        X_test_model = X_test_pad.reshape(
            X_test.shape[0],
            size,
            size,
            1
        )

        X_train_model = np.repeat(
            X_train_model,
            3,
            axis=-1
        )

        X_test_model = np.repeat(
            X_test_model,
            3,
            axis=-1
        )

    elif model_name == "3D CNN":

        X_train_model = X_train.reshape(
            X_train.shape[0],
            bands,
            1,
            1,
            1
        )

        X_test_model = X_test.reshape(
            X_test.shape[0],
            bands,
            1,
            1,
            1
        )

    # ========================================================
    # MODEL
    # ========================================================

    model = Sequential()

    # ========================================================
    # 1D CNN
    # ========================================================

    if model_name == "1D CNN":

        model.add(
            Conv1D(
                32,
                3,
                activation='relu',
                input_shape=(bands,1)
            )
        )

        model.add(MaxPooling1D(2))

        model.add(
            Conv1D(
                64,
                3,
                activation='relu'
            )
        )

        model.add(Flatten())

    # ========================================================
    # 2D CNN
    # ========================================================

    elif model_name == "2D CNN":

        model.add(
            Conv2D(
                32,
                (3,3),
                activation='relu',
                input_shape=X_train_model.shape[1:]
            )
        )

        model.add(MaxPooling2D((2,2)))

        model.add(
            Conv2D(
                64,
                (3,3),
                activation='relu'
            )
        )

        model.add(Flatten())

    # ========================================================
    # 3D CNN
    # ========================================================

    elif model_name == "3D CNN":

        model.add(
            Conv3D(
                8,
                (3,1,1),
                activation='relu',
                padding='same',
                input_shape=X_train_model.shape[1:]
            )
        )

        model.add(MaxPooling3D((2,1,1)))

        model.add(
            Conv3D(
                16,
                (3,1,1),
                activation='relu',
                padding='same'
            )
        )

        model.add(Flatten())

    # ========================================================
    # RNN
    # ========================================================

    elif model_name == "RNN":

        model.add(
            SimpleRNN(
                64,
                input_shape=(bands,1)
            )
        )

    # ========================================================
    # LSTM
    # ========================================================

    elif model_name == "LSTM":

        model.add(
            LSTM(
                64,
                input_shape=(bands,1)
            )
        )

    # ========================================================
    # PRETRAINED MODELS
    # ========================================================

    else:

        if model_name == "ResNet50":

            base_model = ResNet50(
                weights=None,
                include_top=False,
                input_shape=X_train_model.shape[1:]
            )

        elif model_name == "DenseNet121":

            base_model = DenseNet121(
                weights=None,
                include_top=False,
                input_shape=X_train_model.shape[1:]
            )

        elif model_name == "EfficientNetB0":

            base_model = EfficientNetB0(
                weights=None,
                include_top=False,
                input_shape=X_train_model.shape[1:]
            )

        elif model_name == "MobileNetV2":

            base_model = MobileNetV2(
                weights=None,
                include_top=False,
                input_shape=X_train_model.shape[1:]
            )

        model.add(base_model)

        model.add(GlobalAveragePooling2D())

    # ========================================================
    # FINAL LAYERS
    # ========================================================

    model.add(Dense(128, activation='relu'))

    model.add(Dropout(0.4))

    model.add(Dense(num_classes, activation='softmax'))

    # ========================================================
    # OPTIMIZER
    # ========================================================

    if optimizer_name == "Adam":

        optimizer = Adam(
            learning_rate=learning_rate
        )

    elif optimizer_name == "SGD":

        optimizer = SGD(
            learning_rate=learning_rate
        )

    elif optimizer_name == "RMSprop":

        optimizer = RMSprop(
            learning_rate=learning_rate
        )

    # ========================================================
    # COMPILE
    # ========================================================

    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # ========================================================
    # TRAIN
    # ========================================================

    model.fit(
        X_train_model,
        y_train_cat,
        epochs=int(epochs),
        batch_size=int(batch_size),
        verbose=int(verbose_value)
    )

    # ========================================================
    # TEST
    # ========================================================

    pred_test = model.predict(
        X_test_model,
        verbose=0
    )

    pred_test = np.argmax(
        pred_test,
        axis=1
    )

    # ========================================================
    # METRICS
    # ========================================================

    oa = accuracy_score(y_test, pred_test)

    kappa = cohen_kappa_score(
        y_test,
        pred_test
    )

    class_acc = []

    class_table = []

    for i in range(num_classes):

        idx = np.where(y_test == i)[0]

        acc = accuracy_score(
            y_test[idx],
            pred_test[idx]
        )

        class_acc.append(acc)

        class_table.append(
            [
                i + 1,
                round(acc * 100, 2)
            ]
        )

    aa = np.mean(class_acc)

    # ========================================================
    # CLASSWISE TABLE
    # ========================================================

    classwise_df = pd.DataFrame(
        class_table,
        columns=[
            "Class",
            "Accuracy (%)"
        ]
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_test,
        pred_test
    )

    plt.figure(figsize=(8,6))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    confusion_path = "confusion_matrix.png"

    plt.savefig(
        confusion_path,
        bbox_inches='tight'
    )

    plt.close()

    # ========================================================
    # FULL IMAGE PREDICTION
    # ========================================================

    X_all = hsi.reshape(-1, bands)

    X_all = scaler.transform(X_all)

    if model_name in ["1D CNN", "RNN", "LSTM"]:

        X_all_model = X_all.reshape(
            X_all.shape[0],
            bands,
            1
        )

    elif model_name in [

        "2D CNN",
        "ResNet50",
        "DenseNet121",
        "EfficientNetB0",
        "MobileNetV2"

    ]:

        size = 32

        total = size * size

        padding = total - bands

        if padding < 0:

            X_all = X_all[:, :total]

            padding = 0

        X_all_pad = np.pad(
            X_all,
            ((0,0),(0,padding))
        )

        X_all_model = X_all_pad.reshape(
            X_all.shape[0],
            size,
            size,
            1
        )

        X_all_model = np.repeat(
            X_all_model,
            3,
            axis=-1
        )

    elif model_name == "3D CNN":

        X_all_model = X_all.reshape(
            X_all.shape[0],
            bands,
            1,
            1,
            1
        )

    pred_all = model.predict(
        X_all_model,
        verbose=0
    )

    pred_all = np.argmax(
        pred_all,
        axis=1
    )

    pred_map = pred_all.reshape(
        rows,
        cols
    )

    # ========================================================
    # OVERALL CLASSIFICATION MAP
    # ========================================================

    plt.figure(figsize=(6,6))

    plt.imshow(
        pred_map,
        cmap='jet'
    )

    plt.title(
        f"{model_name} Overall Classification Map"
    )

    plt.axis('off')

    overall_map_path = "overall_classification_map.png"

    plt.savefig(
        overall_map_path,
        bbox_inches='tight'
    )

    plt.close()

    # ========================================================
    # GT SAMPLE CLASSIFICATION MAP
    # ========================================================

    gt_sample_map = np.zeros_like(pred_map)

    gt_mask = global_gt > 0

    gt_sample_map[gt_mask] = pred_map[gt_mask]

    plt.figure(figsize=(6,6))

    plt.imshow(
        gt_sample_map,
        cmap='jet'
    )

    plt.title(
        "GT Samples Classification Map"
    )

    plt.axis('off')

    gt_classification_path = "gt_classification_map.png"

    plt.savefig(
        gt_classification_path,
        bbox_inches='tight'
    )

    plt.close()

    # ========================================================
    # GROUND TRUTH MAP
    # ========================================================
    plt.figure(figsize=(6,6))

    plt.imshow(
        global_gt,
        cmap='jet'
    )

    plt.title("Ground Truth Map")

    plt.axis('off')

    gt_map_path = "ground_truth_map.png"

    plt.savefig(
        gt_map_path,
        bbox_inches='tight'
    )

    plt.close()

    # ========================================================
    # RETURN
    # ========================================================

    return (

        "Training Completed Successfully" ,

        f"{oa*100:.2f} %",
        f"{aa*100:.2f} %",
        f"{kappa*100:.2f} %",

        overall_map_path,
        gt_classification_path,  # color_path,
       

        confusion_path,
        classwise_df,
        gt_map_path

    )

# ============================================================
# CSS
# ============================================================


custom_css = """

/* ======================================================
   GLOBAL FONT SETTINGS
====================================================== */

* {

    font-size: 16px !important;

    font-family: "Segoe UI", sans-serif !important;
}

/* ======================================================
   BODY
====================================================== */

body {

    background: linear-gradient(
        135deg,
        #e0f2fe,
        #fdf2f8,
        #ede9fe
    ) !important;
}

/* ======================================================
   MAIN CONTAINER
====================================================== */

.gradio-container {

    background: linear-gradient(
        135deg,
        #e0f2fe,
        #fdf2f8,
        #ede9fe
    ) !important;

    color: #111827 !important;
}

/* ======================================================
   MAIN TITLE
====================================================== */

h1 {

    color: #2563eb !important;

    text-align: center !important;

    font-size: 42px !important;

    font-weight: bold !important;
}

/* ======================================================
   SUB TITLES
====================================================== */

h2,
h3,
h4 {

    color: #7c3aed !important;

    text-align: center !important;

    font-size: 24px !important;

    font-weight: bold !important;
}

/* ======================================================
   PARAGRAPH TEXT
====================================================== */

p,
span,
div {

    font-size: 18px !important;
}

/* ======================================================
   LABELS
====================================================== */

label {

    font-size: 18px !important;

    font-weight: bold !important;
}

/* ======================================================
   TEXTBOXES
====================================================== */

textarea,
input {

    font-size: 18px !important;

    padding: 8px !important;

    color: black !important;

    -webkit-text-fill-color: black !important;
}

/* ======================================================
   DROPDOWN
====================================================== */

select {

    font-size: 18px !important;
}

/* ======================================================
   SLIDERS
====================================================== */

input[type="range"] {

    height: 8px !important;
}

/* ======================================================
   BUTTONS
====================================================== */

button {

    font-size: 18px !important;

    font-weight: bold !important;
}

/* ======================================================
   TAB BUTTONS
====================================================== */

button[role="tab"] {

    background: linear-gradient(
        to right,
        #60a5fa,
        #a78bfa
    ) !important;

    color: white !important;

    border-radius: 14px !important;

    padding: 10px 18px !important;

    margin: 4px !important;

    border: none !important;

    font-size: 18px !important;
}

button[role="tab"][aria-selected="true"] {

    background: linear-gradient(
        to right,
        #2563eb,
        #7c3aed
    ) !important;
}

/* ======================================================
   NORMAL BUTTONS
====================================================== */

.gr-button {

    background: linear-gradient(
        to right,
        #60a5fa,
        #a78bfa
    ) !important;

    color: white !important;

    border-radius: 14px !important;

    padding: 10px 18px !important;

    font-size: 18px !important;
}

/* ======================================================
   TABLE / DATAFRAME
====================================================== */

table,
th,
td {

    font-size: 17px !important;
}

/* ======================================================
   IMAGE LABELS
====================================================== */

.image-container label {

    font-size: 18px !important;
}

/* ======================================================
   REMOVE SHARE BUTTON
====================================================== */

button[aria-label="Share"],
button[title="Share"],
.share-btn,
.gradio-share-button {

    display: none !important;
}

/* ======================================================
   DARK MODE
====================================================== */

.dark h1,
.dark h2,
.dark h3,
.dark h4 {

    color: white !important;
}

"""

# ============================================================
# GUI
# ============================================================

with gr.Blocks(
    title="HyperLab"
) as demo:

    gr.Markdown(
        """
        # HyperLab
        
        ### Hyperspectral Image Classification System
        """
    )

    # ========================================================
    # TAB 1
    # ========================================================

    with gr.Tab("Upload Dataset"):

        hsi_file = gr.File(
            label="Upload HSI (.mat)"
        )

        gt_file = gr.File(
            label="Upload GT (.mat)"
        )

        upload_btn = gr.Button(
            "Load Dataset"
        )

        upload_status = gr.Textbox(
            label="Dataset Info",
            lines=6
        )

        upload_btn.click(
            load_dataset,
            inputs=[
                hsi_file,
                gt_file
            ],
            outputs=upload_status
        )

    # ========================================================
    # TAB 2
    # ========================================================

    with gr.Tab("PCA"):

        pca_components = gr.Slider(
            1,
            50,
            value=30,
            step=1,
            label="PCA Components"
        )

        pca_btn = gr.Button(
            "Apply PCA"
        )

        pca_output = gr.Textbox(
            label="PCA Status"
        )

        pca_btn.click(
            apply_pca,
            inputs=pca_components,
            outputs=pca_output
        )

    # ========================================================
    # TAB 3
    # ========================================================

    with gr.Tab("Model Training"):

        model_name = gr.Dropdown(

            choices=[

                "1D CNN",
                "2D CNN",
                "3D CNN",
                "RNN",
                "LSTM",
                "ResNet50",
                "DenseNet121",
                "EfficientNetB0",
                "MobileNetV2"

            ],

            value="1D CNN",

            label="Select Model"
        )

        train_percent = gr.Slider(
            1,
            100,
            value=20,
            step=1,
            label="Training Sample Percentage"
        )

        epochs = gr.Slider(
            1,
            100,
            value=10,
            step=1,
            label="Epochs"
        )

        batch_size = gr.Slider(
            8,
            256,
            value=64,
            step=8,
            label="Batch Size"
        )

        optimizer_name = gr.Dropdown(
            choices=[
                "Adam",
                "SGD",
                "RMSprop"
            ],
            value="Adam",
            label="Optimizer"
        )

        learning_rate = gr.Slider(
            0.0001,
            0.01,
            value=0.001,
            step=0.0001,
            label="Learning Rate"
        )

        verbose_value = gr.Dropdown(
            choices=[0,1],
            value=1,
            label="Verbose"
        )

        train_btn = gr.Button(
            "Train Model"
        )

        training_status = gr.Textbox(
            label="Training Status",
            lines=3
        )

    # ========================================================
    # TAB 4
    # ========================================================

    with gr.Tab("Results"):

        oa_box = gr.Textbox(
            label="Overall Accuracy"
        )

        aa_box = gr.Textbox(
            label="Average Accuracy"
        )

        kappa_box = gr.Textbox(
            label="Kappa Score"
        )

        with gr.Row():

            classification_map = gr.Image(
                label="Overall Classification Map"
            )
            
            gt_map = gr.Image(
                label="Ground Truth Map"
            )

            gt_classification_map = gr.Image(
                label="GT Samples Classification Map"
            )

        with gr.Row():

            
            confusion_matrix_img = gr.Image(
                label="Confusion Matrix"
            )

        classwise_table = gr.Dataframe(
            headers=["Class", "Accuracy (%)"],
            label="Classwise Accuracy"
        )

        train_btn.click(

            train_model,

            inputs=[

                model_name,
                train_percent,
                epochs,
                batch_size,
                optimizer_name,
                learning_rate,
                verbose_value

            ],

            outputs=[

                training_status,
                oa_box,
                aa_box,
                kappa_box,

                classification_map,
                gt_classification_map,  # color_map,
               

                confusion_matrix_img,
                classwise_table,
                gt_map

            ]
        )

# ============================================================
# LAUNCH
# ============================================================

demo.launch(css=custom_css)

