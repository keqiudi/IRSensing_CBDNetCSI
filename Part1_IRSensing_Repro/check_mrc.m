function check_mrc
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(fileparts(root),'code'));
f = load(fullfile(root,'data','meanpos_parity_fixture.mat'));
x = RemoveEmpty(reshape(GetComplexReverse(fullfile(fileparts(root), ...
    'data','4turn5_16QAM6000B(64).dat')),64,[]));
assert(isequal(x(:,6:end),f.x));
count = numel(f.packet_index);
matlabErrors = zeros(numel(f.ks),2);
for j = 1:numel(f.ks)
    k = double(f.ks(j));
    [xq,yq] = GetQualityMatrix(f.x,f.y,k,1.34);
    if k == 1
        assert(isequal(xq,repmat(double(f.x(:,16)),1,count)));
    end
    actual = GetCSI(yq,GetWeight(xq,k),k,xq);
    err = abs(actual - f.py_csi(:,:,j));
    matlabErrors(j,:) = [max(err,[],'all'),mean(err,'all')];
end
assert(all(isfinite(matlabErrors),'all') && all(matlabErrors(:,1)<1e-5));
result = table(f.ks(:),repmat(count,numel(f.ks),1),repmat(52*count,numel(f.ks),1), ...
    matlabErrors(:,1),matlabErrors(:,2),f.archive_errors(:,1),f.archive_errors(:,2), ...
    'VariableNames',{'k','packets','elements','matlab_max_abs_error','matlab_mean_abs_error', ...
    'archive_max_abs_error','archive_mean_abs_error'});
writetable(result,fullfile(root,'results','matlab_parity.csv'));
disp(result);
end
