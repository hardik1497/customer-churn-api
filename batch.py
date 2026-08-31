import argparse
import pandas as pd
import requests
import json
import os
import logging
import time

def setup_logger():
    if not os.path.exists('logs'):
        os.makedirs('logs')
    logging.basicConfig(
        filename='logs/batch_log.txt',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Batch Score Customers")
    parser.add_argument('--input', type=str, required=True, help="Input CSV file path")
    args = parser.parse_args()

    logger = setup_logger()
    logger.info(f"Starting batch scoring for input file: {args.input}")

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        logger.error(f"Failed to read input file: {e}")
        return

    url = "http://localhost:8000/predict"
    total_requests = 0
    failed_predictions = 0
    total_probability = 0.0
    
    results = []

    for index, row in df.iterrows():
        customer_dict = row.to_dict()
        payload = {"customer": customer_dict}
        total_requests += 1

        try:
            response = requests.post(url, json=payload)
            if response.status_code == 200:
                result = response.json()
                churn_prob = result.get('churn_probability', 0.0)
                churn_pred = result.get('churn_prediction', 'Unknown')
                
                total_probability += churn_prob
                
                # Append to original row
                customer_dict['churn_probability'] = churn_prob
                customer_dict['churn_prediction'] = churn_pred
                results.append(customer_dict)
            else:
                logger.error(f"Failed prediction for row {index}: Status {response.status_code}, Response: {response.text}")
                failed_predictions += 1
                customer_dict['churn_probability'] = None
                customer_dict['churn_prediction'] = 'Error'
                results.append(customer_dict)
                
        except Exception as e:
            logger.error(f"Exception for row {index}: {str(e)}")
            failed_predictions += 1
            customer_dict['churn_probability'] = None
            customer_dict['churn_prediction'] = 'Error'
            results.append(customer_dict)

    # Calculate metrics
    successful_requests = total_requests - failed_predictions
    average_probability = total_probability / successful_requests if successful_requests > 0 else 0.0

    logger.info(f"Total requests: {total_requests}")
    logger.info(f"Failed predictions: {failed_predictions}")
    logger.info(f"Average churn probability: {average_probability:.4f}")

    # Write results
    results_df = pd.DataFrame(results)
    results_df.to_csv('scored_customers.csv', index=False)
    logger.info("Batch scoring completed. Saved results to scored_customers.csv.")

if __name__ == "__main__":
    main()
