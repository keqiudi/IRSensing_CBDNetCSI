function rows = mrc_read_manifests(root,groups)
rows = cell(size(groups,1),1);
identity = {'sample_id','volunteer','label','action_index','split','recording','window'};
for tier = unique(groups(:,1)).'
    source = readtable(fullfile(root,'data',sprintf('manifest_%ddB.csv',tier)),'TextType','string');
    for g = find(groups(:,1)==tier).'
        rows{g} = sortrows(source(source.k==groups(g,2),:),'sample_id');
        t = rows{g};
        assert(height(t)==732 && numel(unique(t.sample_id))==732 && ...
            numel(unique(t.image_path))==732 && all(t.sinr_db==tier));
        assert(isequal(t(:,identity),rows{1}(:,identity)), 'Manifest identities differ');
        recordings = findgroups(t.volunteer,t.recording);
        for antenna = 0:2
            starts = t.(sprintf('r%d_start',antenna));
            stops = t.(sprintf('r%d_stop',antenna));
            assert(all(stops-starts==499));
            for recording = 1:max(recordings)
                [start,order] = sort(starts(recordings==recording));
                stop = stops(recordings==recording);
                stop = stop(order);
                assert(all(start(2:end)>stop(1:end-1)), 'Overlapping packet windows');
            end
        end
    end
end
end
