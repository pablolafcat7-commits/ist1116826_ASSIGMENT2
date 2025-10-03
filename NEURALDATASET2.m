
data = readmatrix('diabetes (1).csv');
x = data(:, 1:end-1);   
y = data(:, end);       

x = normalize(x);      
x = x';                

y= y(:)';            
y_categorical = full(ind2vec(y+1));  

hiddenLayerSize = 20;  
net = patternnet(hiddenLayerSize);

net.divideParam.trainRatio = 0.7;
net.divideParam.valRatio   = 0.15;
net.divideParam.testRatio  = 0.15;

[net,tr] = train(net,x,y_categorical);

y_pred = net(x);
y_pred_class = vec2ind(y_pred) - 1;
accuracy = sum(y_pred_class == y) / length(y);

disp(['Accuracy:',num2str(accuracy*100)]);

figure(1);
plotconfusion(y_categorical, y_pred);
figure(2);
plotperform(tr);
