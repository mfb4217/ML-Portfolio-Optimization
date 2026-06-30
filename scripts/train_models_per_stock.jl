"""
Train classification models for next-day stock direction prediction - PER STOCK.

Models (per stock):
- CART (Classification and Regression Tree)
- OCT (Optimal Classification Tree)
- XGBoost
- Sparse Logistic Regression (Optimal Feature Selection)

Adapted from hw3-starter-v2.ipynb Part (d)
"""

using CSV, DataFrames, Statistics, YAML

# Load shared configuration (seed and hyperparameter grids).
config = YAML.load_file(joinpath(@__DIR__, "..", "configs", "config.yaml"))
seed = config["seed"]
model_cfg = config["models"]

# Data directory
data_dir = joinpath(@__DIR__, "..", "data", "processed")
results_dir = joinpath(@__DIR__, "..", "results")

# Create results directory if it doesn't exist
mkpath(results_dir)
mkpath(joinpath(results_dir, "models", "per_stock"))

println("="^70)
println("NEXT-DAY STOCK DIRECTION PREDICTION - PER STOCK")
println("="^70)

# Load data
println("\n[Step 1] Loading data...")
train_df = CSV.read(joinpath(data_dir, "train_data.csv"), DataFrame)
val_df = CSV.read(joinpath(data_dir, "val_data.csv"), DataFrame)
test_df = CSV.read(joinpath(data_dir, "test_data.csv"), DataFrame)

# Get list of stocks to train on (load from selected_stocks_10.csv)
selected_stocks_file = joinpath(data_dir, "selected_stocks_10.csv")
if isfile(selected_stocks_file)
    selected_stocks_df = CSV.read(selected_stocks_file, DataFrame)
    stocks_to_train = selected_stocks_df[:, "Ticker"]
    println("Loaded $(length(stocks_to_train)) stocks from selected_stocks_10.csv")
else
    # Fallback: use all stocks if file doesn't exist
    stocks_to_train = unique(train_df[:, "Ticker"])
    println("selected_stocks_10.csv not found, using all $(length(stocks_to_train)) stocks")
end

# Store results for all stocks
all_results = DataFrame(
    Stock = String[],
    Model = String[],
    Train_AUC = Float64[],
    Train_Accuracy = Float64[],
    Val_AUC = Float64[],
    Val_Accuracy = Float64[],
    Test_AUC = Float64[],
    Test_Accuracy = Float64[],
    Best_Params = String[],
    Training_Time_Seconds = Float64[]
)

# Loop through each stock
for (stock_idx, stock) in enumerate(stocks_to_train)
    println("\n" * "="^70)
    println("TRAINING MODELS FOR STOCK: $stock ($(stock_idx)/$(length(stocks_to_train)))")
    println("="^70)

    # Filter data for this stock
    train_stock = train_df[train_df[:, "Ticker"] .== stock, :]
    val_stock = val_df[val_df[:, "Ticker"] .== stock, :]
    test_stock = test_df[test_df[:, "Ticker"] .== stock, :]

    # Separate features and target
    feature_cols = setdiff(names(train_stock), ["Date", "Ticker", "Direction"])

    X_train = train_stock[:, feature_cols]
    y_train = train_stock[:, "Direction"]
    y_train = Int.(y_train)

    X_val = val_stock[:, feature_cols]
    y_val = val_stock[:, "Direction"]
    y_val = Int.(y_val)

    X_test = test_stock[:, feature_cols]
    y_test = test_stock[:, "Direction"]
    y_test = Int.(y_test)

    # For time series, we don't use CV - we'll use train/val split for grid search
    # Keep train and val separate

    println("\nLoaded data for $stock:")
    println("  Train: $(nrow(X_train)) samples, $(round(mean(y_train), digits=3)) positive")
    println("  Val:   $(nrow(X_val)) samples, $(round(mean(y_val), digits=3)) positive")
    println("  Test:  $(nrow(X_test)) samples, $(round(mean(y_test), digits=3)) positive")
    println("  Features: $(length(feature_cols))")

    # Store results for this stock
    results = DataFrame(
        Stock = String[],
        Model = String[],
        Train_AUC = Float64[],
        Train_Accuracy = Float64[],
        Val_AUC = Float64[],
        Val_Accuracy = Float64[],
        Test_AUC = Float64[],
        Test_Accuracy = Float64[],
        Best_Params = String[],
        Training_Time_Seconds = Float64[]
    )

    # ============================================================================
    # MODEL 1: CART
    # ============================================================================
    println("\n" * "="^70)
    println("TRAINING CART MODEL for $stock")
    println("="^70)

    start_time = time()

    grid_cart = IAI.GridSearch(
        IAI.OptimalTreeClassifier(
            criterion = :gini,
            localsearch = false,  # CART uses greedy splitting
            random_seed = seed,
        ),
        max_depth = model_cfg["cart"]["max_depth"],
        minbucket = model_cfg["cart"]["minbucket"],
        random_seed = seed,
    )

    println("Running grid search (no CV - time series data)...")
    # For time series, combine train+val, then use split_data to create proper train/val split
    # GridSearch will automatically use the split for validation
    X_trainval = vcat(X_train, X_val)
    y_trainval = vcat(y_train, y_val)
    IAI.fit!(grid_cart, X_trainval, Array(y_trainval), train_proportion=length(y_train)/(length(y_train)+length(y_val)), validation_criterion=:auc)

    lnr_cart = IAI.get_learner(grid_cart)
    params_cart = IAI.get_best_params(grid_cart)
    println("Best parameters: max_depth=$(params_cart[:max_depth]), minbucket=$(params_cart[:minbucket])")

    # Evaluate
    train_auc_cart = IAI.score(lnr_cart, X_train, y_train; criterion = :auc, positive_label = 1)
    train_acc_cart = IAI.score(lnr_cart, X_train, y_train; criterion = :accuracy, positive_label = 1)
    val_auc_cart = IAI.score(lnr_cart, X_val, y_val; criterion = :auc, positive_label = 1)
    val_acc_cart = IAI.score(lnr_cart, X_val, y_val; criterion = :accuracy, positive_label = 1)
    test_auc_cart = IAI.score(lnr_cart, X_test, y_test; criterion = :auc, positive_label = 1)
    test_acc_cart = IAI.score(lnr_cart, X_test, y_test; criterion = :accuracy, positive_label = 1)

    cart_time = time() - start_time

    println("Train AUC: $(round(train_auc_cart, digits=4)), Accuracy: $(round(train_acc_cart, digits=4))")
    println("Val AUC:   $(round(val_auc_cart, digits=4)), Accuracy: $(round(val_acc_cart, digits=4))")
    println("Test AUC:  $(round(test_auc_cart, digits=4)), Accuracy: $(round(test_acc_cart, digits=4))")
    println("Time: $(round(cart_time, digits=2)) seconds")

    push!(results, (
        stock,
        "CART",
        train_auc_cart, train_acc_cart,
        val_auc_cart, val_acc_cart,
        test_auc_cart, test_acc_cart,
        "max_depth=$(params_cart[:max_depth]), minbucket=$(params_cart[:minbucket])",
        cart_time
    ))

    # Save model
    IAI.write_json(joinpath(results_dir, "models", "per_stock", "$(stock)_cart.json"), lnr_cart)

    # ============================================================================
    # MODEL 2: OCT
    # ============================================================================
    println("\n" * "="^70)
    println("TRAINING OCT MODEL for $stock")
    println("="^70)

    start_time = time()

    # Use fixed parameters (no grid search, no CV - too slow)
    oct_depth = model_cfg["oct"]["max_depth"]
    oct_minbucket = model_cfg["oct"]["minbucket"]
    lnr_oct = IAI.OptimalTreeClassifier(
        criterion = :gini,
        max_depth = oct_depth,
        minbucket = oct_minbucket,
        cp = model_cfg["oct"]["cp"],  # Complexity parameter (required when not using GridSearch)
        random_seed = seed,
    )

    println("Training OCT with fixed parameters: max_depth=$(oct_depth), minbucket=$(oct_minbucket)...")
    IAI.fit!(lnr_oct, X_train, Array(y_train))

    println("Parameters: max_depth=$(oct_depth), minbucket=$(oct_minbucket)")

    # Evaluate
    train_auc_oct = IAI.score(lnr_oct, X_train, y_train; criterion = :auc, positive_label = 1)
    train_acc_oct = IAI.score(lnr_oct, X_train, y_train; criterion = :accuracy, positive_label = 1)
    val_auc_oct = IAI.score(lnr_oct, X_val, y_val; criterion = :auc, positive_label = 1)
    val_acc_oct = IAI.score(lnr_oct, X_val, y_val; criterion = :accuracy, positive_label = 1)
    test_auc_oct = IAI.score(lnr_oct, X_test, y_test; criterion = :auc, positive_label = 1)
    test_acc_oct = IAI.score(lnr_oct, X_test, y_test; criterion = :accuracy, positive_label = 1)

    oct_time = time() - start_time

    println("Train AUC: $(round(train_auc_oct, digits=4)), Accuracy: $(round(train_acc_oct, digits=4))")
    println("Val AUC:   $(round(val_auc_oct, digits=4)), Accuracy: $(round(val_acc_oct, digits=4))")
    println("Test AUC:  $(round(test_auc_oct, digits=4)), Accuracy: $(round(test_acc_oct, digits=4))")
    println("Time: $(round(oct_time, digits=2)) seconds")

    push!(results, (
        stock,
        "OCT",
        train_auc_oct, train_acc_oct,
        val_auc_oct, val_acc_oct,
        test_auc_oct, test_acc_oct,
        "max_depth=$(oct_depth), minbucket=$(oct_minbucket) (fixed)",
        oct_time
    ))

    # Save model
    IAI.write_json(joinpath(results_dir, "models", "per_stock", "$(stock)_oct.json"), lnr_oct)

    # ============================================================================
    # MODEL 3: XGBoost
    # ============================================================================
    println("\n" * "="^70)
    println("TRAINING XGBOOST MODEL for $stock")
    println("="^70)

    start_time = time()

    grid_xgb = IAI.GridSearch(
        IAI.XGBoostClassifier(
            random_seed = seed,
        ),
        num_estimators = model_cfg["xgboost"]["num_estimators"],
        max_depth = model_cfg["xgboost"]["max_depth"],
        minbucket = model_cfg["xgboost"]["minbucket"],
        random_seed = seed,
    )

    println("Running grid search (no CV - time series data)...")
    # For time series, combine train+val, then use split_data to create proper train/val split
    X_trainval = vcat(X_train, X_val)
    y_trainval = vcat(y_train, y_val)
    IAI.fit!(grid_xgb, X_trainval, Array(y_trainval), train_proportion=length(y_train)/(length(y_train)+length(y_val)), validation_criterion=:auc)

    lnr_xgb = IAI.get_learner(grid_xgb)
    params_xgb = IAI.get_best_params(grid_xgb)
    println("Best parameters: num_estimators=$(params_xgb[:num_estimators]), max_depth=$(params_xgb[:max_depth]), minbucket=$(params_xgb[:minbucket])")

    # Evaluate
    train_auc_xgb = IAI.score(lnr_xgb, X_train, y_train; criterion = :auc, positive_label = 1)
    train_acc_xgb = IAI.score(lnr_xgb, X_train, y_train; criterion = :accuracy, positive_label = 1)
    val_auc_xgb = IAI.score(lnr_xgb, X_val, y_val; criterion = :auc, positive_label = 1)
    val_acc_xgb = IAI.score(lnr_xgb, X_val, y_val; criterion = :accuracy, positive_label = 1)
    test_auc_xgb = IAI.score(lnr_xgb, X_test, y_test; criterion = :auc, positive_label = 1)
    test_acc_xgb = IAI.score(lnr_xgb, X_test, y_test; criterion = :accuracy, positive_label = 1)

    xgb_time = time() - start_time

    println("Train AUC: $(round(train_auc_xgb, digits=4)), Accuracy: $(round(train_acc_xgb, digits=4))")
    println("Val AUC:   $(round(val_auc_xgb, digits=4)), Accuracy: $(round(val_acc_xgb, digits=4))")
    println("Test AUC:  $(round(test_auc_xgb, digits=4)), Accuracy: $(round(test_acc_xgb, digits=4))")
    println("Time: $(round(xgb_time, digits=2)) seconds")

    push!(results, (
        stock,
        "XGBoost",
        train_auc_xgb, train_acc_xgb,
        val_auc_xgb, val_acc_xgb,
        test_auc_xgb, test_acc_xgb,
        "num_estimators=$(params_xgb[:num_estimators]), max_depth=$(params_xgb[:max_depth]), minbucket=$(params_xgb[:minbucket])",
        xgb_time
    ))

    # Save model
    IAI.write_json(joinpath(results_dir, "models", "per_stock", "$(stock)_xgb.json"), lnr_xgb)

    # ============================================================================
    # MODEL 4: Sparse Logistic Regression (Optimal Feature Selection)
    # ============================================================================
    println("\n" * "="^70)
    println("TRAINING SPARSE LOGISTIC REGRESSION MODEL for $stock")
    println("="^70)

    start_time = time()

    grid_ofs = IAI.GridSearch(
        IAI.OptimalFeatureSelectionClassifier(
            random_seed = seed,
        ),
        sparsity = model_cfg["sparse_logistic_regression"]["sparsity"],
        random_seed = seed,
    )

    println("Running grid search (no CV - time series data)...")
    # For time series, combine train+val, then use split_data to create proper train/val split
    X_trainval = vcat(X_train, X_val)
    y_trainval = vcat(y_train, y_val)
    IAI.fit!(grid_ofs, X_trainval, Array(y_trainval), train_proportion=length(y_train)/(length(y_train)+length(y_val)), validation_criterion=:auc)

    lnr_ofs = IAI.get_learner(grid_ofs)
    params_ofs = IAI.get_best_params(grid_ofs)
    println("Best parameters: sparsity=$(params_ofs[:sparsity])")

    # Evaluate
    train_auc_ofs = IAI.score(lnr_ofs, X_train, y_train; criterion = :auc, positive_label = 1)
    train_acc_ofs = IAI.score(lnr_ofs, X_train, y_train; criterion = :accuracy, positive_label = 1)
    val_auc_ofs = IAI.score(lnr_ofs, X_val, y_val; criterion = :auc, positive_label = 1)
    val_acc_ofs = IAI.score(lnr_ofs, X_val, y_val; criterion = :accuracy, positive_label = 1)
    test_auc_ofs = IAI.score(lnr_ofs, X_test, y_test; criterion = :auc, positive_label = 1)
    test_acc_ofs = IAI.score(lnr_ofs, X_test, y_test; criterion = :accuracy, positive_label = 1)

    ofs_time = time() - start_time

    println("Train AUC: $(round(train_auc_ofs, digits=4)), Accuracy: $(round(train_acc_ofs, digits=4))")
    println("Val AUC:   $(round(val_auc_ofs, digits=4)), Accuracy: $(round(val_acc_ofs, digits=4))")
    println("Test AUC:  $(round(test_auc_ofs, digits=4)), Accuracy: $(round(test_acc_ofs, digits=4))")
    println("Time: $(round(ofs_time, digits=2)) seconds")

    push!(results, (
        stock,
        "SparseLogisticRegression",
        train_auc_ofs, train_acc_ofs,
        val_auc_ofs, val_acc_ofs,
        test_auc_ofs, test_acc_ofs,
        "sparsity=$(params_ofs[:sparsity])",
        ofs_time
    ))

    # Save model
    IAI.write_json(joinpath(results_dir, "models", "per_stock", "$(stock)_sparse_lr.json"), lnr_ofs)

    # ============================================================================
    # SUMMARY FOR THIS STOCK
    # ============================================================================
    println("\n" * "="^70)
    println("RESULTS SUMMARY for $stock")
    println("="^70)

    CSV.write(joinpath(results_dir, "model_comparison_$(stock).csv"), results)
    println("\nResults saved to: $(joinpath(results_dir, "model_comparison_$(stock).csv"))")

    println("\nTest Set Performance (sorted by Test AUC):")
    println("="^70)
    sorted_results = sort(results, :Test_AUC, rev=true)
    for row in eachrow(sorted_results)
        println("$(lpad(row.Model, 25)): Test AUC = $(round(row.Test_AUC, digits=4)), Test Accuracy = $(round(row.Test_Accuracy, digits=4)), Time = $(round(row.Training_Time_Seconds, digits=2))s")
    end

    total_time = sum(results[:, "Training_Time_Seconds"])
    println("\nTotal training time for $stock: $(round(total_time, digits=2)) seconds ($(round(total_time/60, digits=2)) minutes)")

    # Add to all_results
    append!(all_results, results)

    println("\n" * "="^70)
    println("TRAINING COMPLETE for $(stock)!")
    println("="^70)
end

# ============================================================================
# FINAL SUMMARY FOR ALL STOCKS
# ============================================================================
println("\n" * "="^70)
println("FINAL SUMMARY - ALL STOCKS")
println("="^70)
println("\nTrained models for $(length(stocks_to_train)) stocks")
println("Total models: $(nrow(all_results))")
println("\nOverall Results:")
CSV.write(joinpath(results_dir, "model_comparison_all_stocks.csv"), all_results)
println("All results saved to: $(joinpath(results_dir, "model_comparison_all_stocks.csv"))")

