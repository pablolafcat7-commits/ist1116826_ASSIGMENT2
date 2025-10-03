%%DATASET1

data = readtable('diabetes.tab.txt','FileType','text','Delimiter','\t');
X = table2array(data(:,1:10));
Y = table2array(data(:,11));
D = [X Y];   


%ANFIS
%load the data
%use the comand 


fis0 = genfis2(X, Y, 0.5);  
Ypred = evalfis(X, anfis);
rmse = sqrt(mean((Y - Ypred).^2));
R2 = 1 - sum((Y - Ypred).^2) / sum((Y - mean(Y)).^2);
