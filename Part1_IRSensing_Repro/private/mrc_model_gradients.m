function [loss,gradients,state] = mrc_model_gradients(net,x,y,regularized,l2,clip)
[probabilities,state] = forward(net,x);
loss = crossentropy(probabilities,y);
objective = loss;
for index = regularized.'
    weights = net.Learnables.Value{index};
    objective = objective + 0.5*l2*sum(weights.^2,'all');
end
gradients = dlgradient(objective,net.Learnables);
normSquared = 0;
for value = gradients.Value.'
    normSquared = normSquared + sum(value{1}.^2,'all');
end
factor = clip/max(sqrt(normSquared),clip);
gradients = dlupdate(@(g) g.*factor,gradients);
end
