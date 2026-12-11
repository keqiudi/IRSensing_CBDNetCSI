function split = mrc_make_splits(rows)
canonical = rows.split=="test";
assert(nnz(canonical)==244 && all(canonical | rows.split=="train"));
assert(isequal(canonical,mod(rows.action_index,3)==2));
split = false(height(rows),10);
split(:,1) = canonical;
strata = findgroups(rows.volunteer,rows.label);
assert(max(strata)==21);
for seed = 2:10
    stream = RandStream('mt19937ar','Seed',seed);
    for stratum = 1:max(strata)
        positions = find(strata==stratum);
        nTest = nnz(canonical(positions));
        assert(3*nTest==numel(positions));
        split(positions(randperm(stream,numel(positions),nTest)),seed) = true;
    end
end
assert(all(sum(split,1)==244) && size(unique(split.','rows'),1)==10);
end
