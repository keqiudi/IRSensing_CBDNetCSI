function check_hampel_parity
root = fileparts(fileparts(mfilename('fullpath')));
assert(strcmp(version('-release'),'2023b'), 'Parity requires MATLAB R2023b');
data = load(fullfile(root,'runtime','hampel_parity_input.mat'));
case_name = string(data.case_names(:));
count = numel(case_name);
matlab_release = repmat("R" + string(version('-release')),count,1);
n_elements = repmat(size(data.source,1)*size(data.source,2),count,1);
replaced_elements = zeros(count,1);
different_elements = zeros(count,1);
max_abs_error = zeros(count,1);
for i = 1:count
    source = data.source(:,:,i);
    filtered = hampel(source,5,3);
    expected = data.python_filtered(:,:,i);
    replaced_elements(i) = nnz(filtered~=source);
    different_elements(i) = nnz(filtered~=expected);
    max_abs_error(i) = max(abs(filtered-expected),[],'all');
end
parity = table(case_name,matlab_release,n_elements,replaced_elements,different_elements,max_abs_error);
writetable(parity,fullfile(root,'results','hampel_parity.csv'));
fprintf('Hampel parity against %s: %d cases, %d elements, %d differences, max error %.17g\n', ...
    matlab_release(1),count,sum(n_elements),sum(different_elements),max(max_abs_error));
assert(max(max_abs_error)<1e-12, 'Hampel differs from MATLAB');
end
