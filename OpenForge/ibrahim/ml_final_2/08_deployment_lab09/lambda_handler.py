# AWS Lambda handler template for an already packaged model.
# Configure the Lambda runtime, dependencies, IAM role and Function URL/API Gateway in AWS.
import json
import joblib

model = joblib.load("iris_model.joblib")
LABELS = ["setosa", "versicolor", "virginica"]

def lambda_handler(event, context):
    try:
        body = event.get("body", event)
        if isinstance(body, str):
            body = json.loads(body)

        values = [[
            float(body["sepal_length"]),
            float(body["sepal_width"]),
            float(body["petal_length"]),
            float(body["petal_width"])
        ]]
        prediction = int(model.predict(values)[0])
        response = {
            "class_id": prediction,
            "class_name": LABELS[prediction]
        }
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(response)
        }
    except (KeyError, TypeError, ValueError) as error:
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(error)})
        }
