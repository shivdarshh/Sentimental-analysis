# Twitter Sentiment Analysis App

A Streamlit-based web application that analyzes the sentiment of Twitter data using machine learning. The app classifies tweets as Positive, Negative, or Neutral and displays the results with a color-coded bar chart.

## Features

- **Sentiment Classification**: Uses Logistic Regression classifier to predict sentiment
- **Real-time Analysis**: Enter tweets and get instant sentiment predictions
- **Visual Analytics**: Color-coded bar chart showing sentiment distribution
  - Positive: Green (#2ca02c)
  - Negative: Red (#d62728)
  - Neutral: Blue (#1f77b4)
- **Dataset Support**: Works with both training and validation Twitter datasets
- **Text Preprocessing**: Automatic cleaning of URLs, mentions, hashtags, and punctuation

## Prerequisites

- Python 3.7+
- pip (Python package manager)

## Installation

1. Clone or download this project to your local machine

2. Install the required dependencies:
```bash
pip install streamlit pandas numpy scikit-learn altair
```

## How to Run

1. Ensure you have the Twitter dataset files in the project directory:
   - `twitter_training.csv` (primary dataset)
   - `twitter_validation.csv` (fallback dataset)

2. Run the Streamlit application:
```bash
streamlit run app.py
```

3. The application will open in your default web browser at `http://localhost:8501`

## Authentication

The app requires user authentication. A default user is provided for testing:
- **Username**: admin
- **Password**: admin

You can sign up for new accounts using the Signup tab.

## Usage

1. **Login/Signup**: Use the provided credentials or create a new account.
2. **Input Tweets**: Enter one or more tweets in the text area (separate by commas or new lines)
3. **Classify**: Click the "Classify Sentiment" button to analyze the tweets
4. **View Results**:
   - See the predictions in a table format
   - View the sentiment distribution in a color-coded bar chart
5. **Explore Data**: Use the sidebar to view dataset samples and model accuracy

## File Structure

```
twitter-sentiment-analysis/
├── app.py              # Main application file
├── README.md           # This file
├── twitter_training.csv    # Training dataset
└── twitter_validation.csv  # Validation dataset
```

## Technical Details

- **Model**: Multinomial Naive Bayes classifier
- **Vectorization**: TF-IDF with 5000 features
- **Preprocessing**: Text cleaning including URL removal, lowercase conversion, and punctuation removal
- **Visualization**: Altair library for custom color-coded charts
- **Framework**: Streamlit for web interface

## Dataset Format

The application supports two dataset formats:
1. 4-column format: `id`, `entity`, `sentiment`, `text`
2. 3-column format: `entity`, `sentiment`, `text`

## Model Performance

The sidebar displays the model's accuracy score on the test dataset, giving you insight into the classifier's performance.

## Customization

You can modify the color scheme in `app.py` by changing the color values in the Altair chart configuration:
```python
range=['#2ca02c', '#d62728', '#1f77b4']  # Green, Red, Blue
```

## Troubleshooting

- Ensure the dataset files are in the correct location
- Check that all required Python packages are installed
- Verify the dataset format matches the expected structure

## License

This project is open source and available under the MIT License.
