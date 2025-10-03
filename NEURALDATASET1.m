
data = readtable('diabetes.tab.txt', 'FileType', 'text', 'Delimiter', '\t');
N=11;
X = table2array(data(:,1:N-1))'; 
Y = table2array(data(:,N))';     


neuronas = 15;   
net = fitnet(neuronas, 'trainlm'); 

net.divideParam.trainRatio = 0.7;
net.divideParam.valRatio   = 0.15;
net.divideParam.testRatio  = 0.15;

[net, tr] = train(net, X, Y);

y_pred = net(X);

y_train = Y(tr.trainInd);
y_val   = Y(tr.valInd);
y_test  = Y(tr.testInd);

y_pred_train = y_pred(tr.trainInd);
y_pred_val   = y_pred(tr.valInd);
y_pred_test  = y_pred(tr.testInd);

mse_train = mean((y_train - y_pred_train).^2);
mse_val   = mean((y_val   - y_pred_val).^2);
mse_test  = mean((y_test  - y_pred_test).^2);

rmse = sqrt(mse_test);
R2 = 1 - sum((y_test - y_pred_test).^2) / sum((y_test - mean(y_test)).^2);

disp(['RMSE:',num2str(rmse)]);
disp(['R2:',num2str(R2)]);

figure(1);
plotperform(tr);

figure(2);
plotregression(Y, y_pred, 'Regression (All Data)');

figure(3);
ploterrhist(Y - y_pred);
