%%DATASET2
close all
clear all
data=readtable('diabetes (1).csv');
x = table2array(data(:,1:end-1));
Y = table2array(data(:,end));
x = normalize(x);
D = [x Y];   
cv = cvpartition(size(D,1),'HoldOut',0.3);
trainData = D(training(cv),:);
testData  = D(test(cv),:);

numMFs = 3;         
mfType = 'gaussmf'; 
initFIS = genfis1(trainData,numMFs,mfType);
epoch_n=150;

[chkFIS, trainError, stepSize, chkFIS_epoch, chkError] = anfis( ...
    trainData, initFIS, [epoch_n 0 0.01 0.9], [], testData);

y_pred = evalfis(testData(:,1:end-1), chkFIS);
y_pred_class = y_pred > 0.5;

acc = sum(y_pred_class == testData(:,end)) / size(testData,1);

disp(['Accuracy:',num2str(acc*100)]);

% 

