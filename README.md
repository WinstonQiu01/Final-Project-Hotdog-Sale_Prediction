# HotDog Forecast

## Context, User, and Problem

HotDog Forecast is designed for small hot dog vendors who need to decide how many hot dogs to prepare before opening. Preparing too many hot dogs creates food waste and cost loss, while preparing too few creates missed sales and unhappy customers.

The target user is a small food vendor operating in a high-variability environment such as a campus, beach, downtown area, park, or tourist location.

## Solution and Design

This project is a Streamlit app that helps the vendor forecast future hot dog demand. The user can enter an exact vendor location, select either one prediction date or a date range, upload historical sales data if available, and enter recent 7-day sales.

The app automatically:
- pins the vendor location on a map
- retrieves weather forecast data
- checks U.S. holiday status
- estimates location traffic level
- calculates recent sales trend
- generates a rule-based forecast
- generates a machine learning forecast
- creates a final blended prep recommendation

## Why GenAI / AI Is Useful

This task requires combining multiple business signals: historical demand, recent sales, weather, location, holidays, seasonality, and local traffic patterns. A simple average does not capture these factors. This tool improves the workflow by combining structured data and contextual signals into a clear recommendation.

## Forecasting Methods

The app uses three forecasting outputs:

1. **Baseline**
   - Recent 7-day average sales

2. **Rule-Based Forecast**
   - Starts with recent average sales
   - Adjusts for weather, rain, seasonality, weekend, holiday status, location type, traffic score, and sales trend

3. **Machine Learning Forecast**
   - If the user uploads historical sales data, the app trains a location-specific Random Forest model
   - If the user has no historical data, the app uses a fallback synthetic model

The final recommendation blends the rule-based and ML forecasts.

## Evaluation and Results

The machine learning model is evaluated using Mean Absolute Error, or MAE. If the user uploads enough historical data, the app reports the MAE for the uploaded-data model. If no historical data is uploaded, the app reports the MAE of the fallback synthetic model.

The system is compared against a simple baseline: the recent 7-day average.

Good output means:
- the recommendation is close to expected demand
- the explanation matches the input context
- the tool avoids extreme overproduction or underproduction
- the model clearly shows when human review is needed

## Failure Cases and Human Oversight

The app may fail when there are unusual local events, road closures, sudden tourist surges, bad weather data, missing sales history, or unreliable recent sales data.

The recommendation is decision support only. The vendor should review the final prep quantity before making purchasing or prep decisions.

## Setup Instructions

1. Clone this repository.

2. Install dependencies:

```bash
pip install -r requirements.txt

2. Input 'streamlit run app.py' to run the app