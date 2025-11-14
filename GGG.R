library(tidyverse)
library(tidymodels)
library(vroom)
library(patchwork)
library(ggplot2)
library(dplyr)
library(embed)

traindata <- vroom("~/Documents/Fall 2025/Stat 348/GGG/train.csv")
testdata <- vroom("~/Documents/Fall 2025/Stat 348/GGG/test.csv")

library(bonsai)
library(lightgbm)


#BART
bart_model <- bart(trees=500) %>% 
  set_engine("dbarts") %>% 
  set_mode("classification")

ggg_rec <- recipe(type ~ ., data = traindata) 


ggg_wf <- workflow() %>%
  add_model(bart_model) %>%
  add_recipe(ggg_rec) 


final_wf <- fit(ggg_wf, data = traindata)

final_preds <- predict(final_wf, new_data = testdata, type="class")

submission <- testdata %>%
  select(id) %>%
  bind_cols(final_preds)%>%
  rename(type = .pred_class)

write_csv(submission, "~/Documents/Fall 2025/Stat 348/GGG/BART.csv")


# Random Forests
ggg_rec <- recipe(type ~ ., data = traindata)   


my_mod <- rand_forest(mtry = tune(),
                      min_n=tune(),
                      trees=200) %>%
  set_engine("ranger") %>%
  set_mode("classification")


GGG_workflow <- workflow() %>%
  add_recipe(ggg_rec) %>%
  add_model(my_mod)



tuning_grid <- grid_regular(
  mtry(range = c(1, 10)),   
  min_n(range = c(2, 10)),
  levels = 5)


folds <- vfold_cv(traindata, v = 5, repeats=1)
CV_results <- GGG_workflow %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(accuracy))

bestTune <- CV_results %>%
  select_best(metric = "accuracy")


final_wf <-
  GGG_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=traindata)


final_preds <- predict(final_wf, new_data = testdata, type="class")



submission <- testdata %>%
  select(id) %>%
  bind_cols(final_preds)%>%
  rename(type = .pred_class)

write_csv(submission, "~/Documents/Fall 2025/Stat 348/GGG/ranforest.csv")


#SVM

library(tidymodels)
library(themis)
set.seed(123)

ggg_rec <- recipe(type ~ ., data = traindata) %>%
  step_dummy(all_nominal_predictors()) %>%  
  step_smote(type)                          

prepped_recipe <- prep(ggg_rec)
baked <- bake(prepped_recipe, new_data = traindata)

svmRadial <- svm_rbf(
  rbf_sigma = tune(),
  cost = tune()
) %>%
  set_mode("classification") %>%
  set_engine("kernlab")


svmRadial_wf <- workflow() %>%
  add_model(svmRadial) %>%
  add_recipe(ggg_rec)


svmRadial_grid <- grid_regular(
  rbf_sigma(range = c(-3, 3)), 
  cost(range = c(-3, 3)),
  levels = 5                   
)


folds <- vfold_cv(traindata, v = 5)

svmRadial_tuned <- svmRadial_wf %>%
  tune_grid(
    resamples = folds,
    grid = svmRadial_grid,
    metrics = metric_set(roc_auc, accuracy)
  )


bestRadial <- svmRadial_tuned %>%
  select_best(metric = "roc_auc")

final_wf <- svmRadial_wf %>%
  finalize_workflow(bestRadial) %>%
  fit(data = traindata)

final_preds <- predict(final_wf, new_data = testdata, type = "class")


submission <- testdata %>%
  select(id) %>%
  bind_cols(final_preds)%>%
  rename(type = .pred_class)

write_csv(submission, "~/Documents/Fall 2025/Stat 348/GGG/svmRadial.csv")


#KNN

ggg_rec <- recipe(type ~ ., data = traindata)  

knn_model <- nearest_neighbor(neighbors=tune()) %>% 
  set_mode("classification") %>%
  set_engine("kknn")

knn_wf <- workflow() %>%
  add_recipe(ggg_rec) %>%
  add_model(knn_model)


set.seed(123)
folds <- vfold_cv(traindata, v = 5)

knn_grid <- grid_regular(
  neighbors(range = c(1, 25)),  
  levels = 10
)


knn_results <- knn_wf %>%
  tune_grid(
    resamples = folds,
    grid = knn_grid,
    metrics = metric_set(accuracy)
  )


best_knn <- knn_results %>%
  select_best(metric = "accuracy")


final_knn_wf <- knn_wf %>%
  finalize_workflow(best_knn)


final_knn_fit <- final_knn_wf %>%
  fit(data = traindata)


final_preds <- predict(final_knn_fit, new_data = testdata, type = "class")

submission <- testdata %>%
  select(id) %>%
  bind_cols(final_preds)%>%
  rename(type = .pred_class)

write_csv(submission, "~/Documents/Fall 2025/Stat 348/GGG/KNN.csv")


#datarobot

DR <- vroom("~/Documents/Fall 2025/Stat 348/GGG/datarobot.csv") %>%
  select(id, type_PREDICTION) %>%
  rename(type = type_PREDICTION)

write_csv(DR, "~/Documents/Fall 2025/Stat 348/GGG/DataR.csv")


#Naive Bayes
library(tidymodels)
library(discrim)
library(naivebayes)

ggg_rec <- recipe(type ~ ., data = traindata)

nb_model <- naive_Bayes(Laplace=tune(), smoothness=tune()) %>%
  set_mode("classification") %>%
  set_engine("naivebayes") 

nb_wf <- workflow() %>%
  add_recipe(ggg_rec) %>%
  add_model(nb_model)

tuning_grid <- grid_regular(
   smoothness(),   
   Laplace(),
   levels = 7)



folds <- vfold_cv(traindata, v = 5, repeats=1)
CV_results <- nb_wf %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(accuracy))

bestTune <- CV_results %>%
  select_best(metric = "accuracy")


final_wf <-
  nb_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=traindata)


final_preds <- predict(final_wf, new_data = testdata, type = "class")

submission <- testdata %>%
  select(id) %>%
  bind_cols(final_preds)%>%
  rename(type = .pred_class)

write_csv(submission, "~/Documents/Fall 2025/Stat 348/GGG/NaiveB.csv")

stack

library(agua) 

h2o::h2o.init()

ggg_rec <- recipe(type ~ ., data = traindata)
                          

prepped_recipe <- prep(ggg_rec)
baked <- bake(prepped_recipe, new_data = traindata)

auto_model <- auto_ml() %>%
  set_engine("h2o", max_models= 15) %>%
  set_mode("classification")

automl_wf <- workflow() %>%
  add_recipe(ggg_rec) %>%
  add_model(auto_model) %>%
  fit(data=traindata)


final_preds <- predict(automl_wf, new_data = testdata, type = "class")

submission <- testdata %>%
  select(id) %>%
  bind_cols(final_preds)%>%
  rename(type = .pred_class)

write_csv(submission, "~/Documents/Fall 2025/Stat 348/GGG/stack.csv")

stack <- vroom("~/Documents/Fall 2025/Stat 348/GGG/stack.csv") 
write_csv(stack, "~/Documents/Fall 2025/Stat 348/GGG/finalstack.csv")
