# Balance the classes using tiered class-aware data augmentation. 
# This is a simple implementation of the method described in the paper "Class-Balanced Loss Based on Effective Number of Samples" (https://arxiv.org/abs/1901.05555). 
# The idea is to augment the data for classes with fewer samples more aggressively than for classes with more samples.
# https://www.kaggle.com/code/alipakzad/traffic-signs-classification-cnn-vs-vgg-effnet