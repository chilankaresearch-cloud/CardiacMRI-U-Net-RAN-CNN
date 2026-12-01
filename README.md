# Automated Cardiovascular Disease Detection Using U-Net-Guided Region-Aware Normalization and Deep CNN Classification

## Software Requirement

- Spyder (Anaconda 3)

## How to use Spyder in Windows

1. Search Anaconda Navigator in Google search: [https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)
2. Download Anaconda Navigator and execute the file.
3. Open Anaconda Navigator (Anaconda 3) from Windows search.
4. Scroll down, find Spyder, and click the Launch button.
5. Spyder will install automatically. Complete the installation.

## Packages installation

Open the Anaconda Prompt, enter each package installation command one by one, and press Enter.

```text
pip install numpy
pip install torch
pip install matplotlib
pip install nibabel
pip install scipy
pip install scikit-learn
pip install pillow
pip install tqdm
```

## Dataset

Download the dataset from [Kaggle: Automated Cardiac Diagnosis Challenge (MICCAI 2017)](https://www.kaggle.com/datasets/samdazel/automated-cardiac-diagnosis-challenge-miccai17). Extract the downloaded dataset and place its `database` folder beside `Main.py`. Keep the `training` and `testing` patient folders in the `database` folder so the project has this layout:

```text
database/
  training/
    patient001/
    ...
  testing/
    patient101/
    ...
```

## Execution Steps

1. Open Spyder IDE.
2. Unzip the project file.
3. Load the given script (`Main.py`) in Spyder IDE.
4. Run the script in Spyder IDE.
