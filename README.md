# ML-Project-2

**Student Name:** Karahan Ballı   
**Student ID:** 23291194   
**Course:** Machine Learning  
**Assignment:** Maximum Likelihood Estimation

## Project Overview

This project models traffic flow using a Poisson distribution and estimates the parameter λ using the Maximum Likelihood Estimation (MLE) method. The dataset consists of the number of vehicles passing through a main road in one-minute intervals.

## Problem Description

The goal is to estimate the most suitable Poisson parameter λ for the observed traffic counts. Both theoretical derivation and numerical optimization are used. The project also includes a comparison between the real data histogram and the Poisson PMF, as well as an outlier analysis.

## Data

The observed traffic data is:

`[12, 15, 10, 8, 14, 11, 13, 16, 9, 12, 11, 14, 10, 15]`

## Method

The following steps were applied in this project:

- Derivation of the likelihood and log-likelihood functions for the Poisson distribution
- Analytical derivation of the MLE estimator
- Numerical estimation using `scipy.optimize.minimize`
- Visualization with histogram and Poisson PMF
- Outlier analysis by adding an extreme value to the dataset

## Results

- Analytical MLE estimate: `12.142857`
- Numerical MLE estimate: `12.142857`
- New λ after adding an outlier: `24.666667`

These results confirm that for a Poisson distribution, the MLE estimate of λ is equal to the sample mean.

## Project Structure

- `src/mle_poisson_traffic.py` → main Python implementation
- `report/` → report file and generated figures
- `requirements.txt` → required Python libraries

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the project with:

```bash
python src/mle_poisson_traffic.py
```

## Discussion

The results show that the Poisson model provides a reasonable fit for the given traffic data. The analytical and numerical MLE estimates match exactly, confirming the theoretical result. However, when an extreme outlier is added, the estimated λ changes significantly, showing that MLE is sensitive to outliers.