# Overview

## Objective

Our objective is to predict the active electrical energy consumption (`active_power`, in Watts) of a household in northeast Mexico using electricity consumption metrics and meteorological data.

## Expected added value 

This project can be useful for residents in this household and energy providers to better understand energy consumption patterns (how weather conditions and time of the day drive electricity usage), anticipate the periods with the highest consumption (peak consumption) and try to reduce their energy cost (optimize appliance usage).

## Data

We use the "Household Energy Consumption Enriched with Weather Data in Northeast of Mexico" dataset (Mendeley Data, `https://data.mendeley.com/datasets/tvhygj8rgg/1`), collected over a 14-month period (from November 5, 2022 to January 5, 2024).

The dataset encompasses information obtained from energy consumption in a residence located in the northeast region of Mexico over a span of 14 months. Each data point was recorded at one-minute intervals and features energy-related metrics enriched with weather data provided by OpenWeather, under a free license. 

The data we work on comes from a smart meter device (AT-Q-SY1 WiFi) connected directly to the main energy of the household, then transmitted to a Raspberry Pi for storage and organization of the above through Python. This dataset was enriched with weather data provided by OpenWeather API.

Features (19 raw variables):
- Electrical: `active_power` (target), `current`, `voltage`, `reactive_power`, `apparent_power`, `power_factor`.
- Weather: `main`, `description`, `temp`, `feels_like`, `temp_min`, `temp_max`, `pressure`, `humidity`, `speed`, `deg`, `temp_t+1`, `feels_like_t+1`.
- Temporal: `date`.