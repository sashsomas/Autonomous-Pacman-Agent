# naiveBayes.py
# -------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and Pieter 
# Abbeel in Spring 2013.
# For more info, see http://inst.eecs.berkeley.edu/~cs188/pacman/pacman.html

import util
import classificationMethod
import math

class NaiveBayesClassifier(classificationMethod.ClassificationMethod):
    """
    See the project description for the specifications of the Naive Bayes classifier.

    Note that the variable 'datum' in this code refers to a counter of features
    (not to a raw samples.Datum).
    """
    def __init__(self, legalLabels):
        self.legalLabels = legalLabels
        self.type = "naivebayes"
        self.k = 1 # this is the smoothing parameter, ** use it in your train method **
        self.automaticTuning = False # Look at this flag to decide whether to choose k automatically ** use this in your train method **

    def setSmoothing(self, k):
        """
        This is used by the main method to change the smoothing parameter before training.
        Do not modify this method.
        """
        self.k = k

    def train(self, trainingData, trainingLabels, validationData, validationLabels):
        """
        Outside shell to call your method. Do not modify this method.
        """

        # might be useful in your code later...
        # this is a list of all features in the training set.
        self.features = list(set([ f for datum in trainingData for f in datum.keys() ]));

        if (self.automaticTuning):
            kgrid = [0.001, 0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50]
        else:
            kgrid = [self.k]

        self.trainAndTune(trainingData, trainingLabels, validationData, validationLabels, kgrid)

    def trainAndTune(self, trainingData, trainingLabels, validationData, validationLabels, kgrid):
        """
        Trains the classifier by collecting counts over the training data, and
        stores the Laplace smoothed estimates so that they can be used to classify.
        Evaluate each value of k in kgrid to choose the smoothing parameter
        that gives the best accuracy on the held-out validationData.

        trainingData and validationData are lists of feature Counters.  The corresponding
        label lists contain the correct label for each datum.

        To get the list of all possible features or labels, use self.features and
        self.legalLabels.
        """

        labelCounts = util.Counter()
        featureOnCounts = util.Counter()
        for i in range(len(trainingData)):
            datum = trainingData[i]
            y = trainingLabels[i]
            labelCounts[y] += 1
            for f in self.features:
                if datum[f] > 0:
                    featureOnCounts[(f, y)] += 1
        self.prior = util.Counter()
        totalLabels = float(sum(labelCounts.values()))
        for y in self.legalLabels:
            self.prior[y] = (labelCounts[y] / totalLabels) if totalLabels > 0 else 0.0
        bestK = None
        bestAccuracy = -1
        bestConditionalProb = None
        for k in kgrid:
            conditionalProb = util.Counter()
            for y in self.legalLabels:
                denom = labelCounts[y] + 2.0 * k
                if denom == 0:
                    denom = 1.0
                for f in self.features:
                    onCount = featureOnCounts[(f, y)]
                    conditionalProb[(f, y)] = (onCount + k) / denom
            self.conditionalProb = conditionalProb
            self.k = k
            predictions = self.classify(validationData)
            correct = 0
            for i in range(len(validationLabels)):
                if predictions[i] == validationLabels[i]:
                    correct += 1
            accuracy = correct / float(len(validationLabels)) if len(validationLabels) > 0 else 0.0
            if (accuracy > bestAccuracy) or (accuracy == bestAccuracy and (bestK is None or k < bestK)):
                bestAccuracy = accuracy
                bestK = k
                bestConditionalProb = conditionalProb
        self.conditionalProb = bestConditionalProb
        self.k = bestK

    def classify(self, testData):
        """
        Classify the data based on the posterior distribution over labels.

        You shouldn't modify this method.
        """
        guesses = []
        self.posteriors = [] # Log posteriors are stored for later data analysis (autograder).
        for datum in testData:
            posterior = self.calculateLogJointProbabilities(datum)
            guesses.append(posterior.argMax())
            self.posteriors.append(posterior)
        return guesses

    def calculateLogJointProbabilities(self, datum):
        """
        Returns the log-joint distribution over legal labels and the datum.
        Each log-probability should be stored in the log-joint counter, e.g.
        logJoint[3] = <Estimate of log( P(Label = 3, datum) )>

        To get the list of all possible features or labels, use self.features and
        self.legalLabels.
        """
        logJoint = util.Counter()

        for y in self.legalLabels:
            if self.prior[y] == 0:
                logProb = float('-inf')
            else:
                logProb = math.log(self.prior[y])
            for f in self.features:
                pOn = self.conditionalProb[(f, y)]
                if pOn <= 0:
                    pOn = 1e-12
                elif pOn >= 1:
                    pOn = 1 - 1e-12
                if datum[f] > 0: 
                    logProb += math.log(pOn)
                else:
                    logProb += math.log(1 - pOn)
            logJoint[y] = logProb
        return logJoint        

    def findHighOddsFeatures(self, label1, label2):
        """
        Returns the 100 best features for the odds ratio:
                P(feature=1 | label1)/P(feature=1 | label2)

        Note: you may find 'self.features' a useful way to loop through all possible features
        """
        featuresOdds = []

        eps = 1e-12
        oddsList = []
        for f in self.features:
            p1 = self.conditionalProb[(f, label1)]
            p2 = self.conditionalProb[(f, label2)]
            odds = (p1 + eps) / (p2 + eps)
            oddsList.append((odds, f))
        oddsList.sort(key=lambda x: x[0], reverse=True)
        featuresOdds = [f for (_, f) in oddsList[:100]]
        return featuresOdds
