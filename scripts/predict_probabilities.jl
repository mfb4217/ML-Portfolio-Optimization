"""
Julia helper script to get probability predictions from IAI models.

This script is called from Python to get P(up) predictions.
Usage: julia predict_probabilities.jl <model_path> <features_csv> <output_csv>
"""

using CSV, DataFrames

# Get command line arguments
model_path = ARGS[1]
features_path = ARGS[2]
output_path = ARGS[3]

# Load model
model = IAI.read_json(model_path)

# Load features
X = CSV.read(features_path, DataFrame)

# Get probabilities
probs = IAI.predict_proba(model, X)

# Extract probability of class 1 (up direction)
# According to IAI docs: predict_proba returns an AbstractDataFrame with columns
# named after class labels. For binary classification with classes 0 and 1,
# columns will be "0" and "1" (or possibly other names).
if isa(probs, DataFrame)
    # DataFrame case: get the column for class 1
    # Try common column names for class 1
    col_names = names(probs)
    if "1" in col_names
        probs_up = probs[:, "1"]
    elseif "1.0" in col_names
        probs_up = probs[:, "1.0"]
    elseif length(col_names) == 2
        # If there are exactly 2 columns, take the second one (class 1)
        probs_up = probs[:, 2]
    else
        error("Could not identify class 1 column in predict_proba output. Columns: $col_names")
    end
elseif isa(probs, Matrix)
    # Matrix case: take the second column (class 1)
    probs_up = vec(probs[:, 2])
elseif isa(probs, AbstractVector)
    # Vector case: use as is (assumes it's already probabilities for class 1)
    probs_up = probs
else
    error("Unexpected type from predict_proba: $(typeof(probs))")
end

# Ensure it's a vector
if !isa(probs_up, Vector)
    probs_up = vec(probs_up)
end

# Save to CSV
probs_df = DataFrame(Probability = probs_up)
CSV.write(output_path, probs_df)

