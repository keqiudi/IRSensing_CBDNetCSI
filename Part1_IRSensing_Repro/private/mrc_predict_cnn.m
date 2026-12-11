function cnn = mrc_predict_cnn(net,pixels,classes,batchSize)
cnn = strings(size(pixels,4),1);
for start = 1:batchSize:numel(cnn)
    batch = start:min(start+batchSize-1,numel(cnn));
    x = single(pixels(:,:,:,batch));
    if isa(pixels,'uint8')
        x = x/255;
    end
    x = dlarray(gpuArray(x),'SSCB');
    probabilities = gather(extractdata(predict(net,x)));
    assert(all(isfinite(probabilities),'all'));
    [~,label] = max(probabilities,[],1);
    cnn(batch) = classes(label);
end
end
