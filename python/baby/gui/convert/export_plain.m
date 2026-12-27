function export_plain(source, destination)
%EXPORT_PLAIN Save an experiment without Matlab objects
%   EXPORT_PLAIN(SOURCE, DESTINATION) converts every cExperiment and
%   cTimelapse file in the folder SOURCE to plain structs, and saves these in
%   the folder DESTINATION. The original files are not changed. Then run:
%
%       baby-gui-convert --plain DESTINATION OUTPUT
%
%   This is only required if baby-gui-convert cannot read the original files.
%   The baby-gui classes must be on the path, as well as those in
%   baby-gui-migration for experiments created by DISCO.

assert(~strcmp(source, destination), 'The folders must be different');
if ~exist(destination, 'dir'), mkdir(destination); end
files = [dir(fullfile(source, 'cExperiment*.mat')); ...
    dir(fullfile(source, '*cTimelapse*.mat'))];
for f = 1:numel(files)
    fprintf('Converting %s\n', files(f).name);
    data = load(fullfile(source, files(f).name));
    names = fieldnames(data);
    for n = 1:numel(names)
        data.(names{n}) = to_plain(data.(names{n}), {});
    end
    save(fullfile(destination, files(f).name), '-struct', 'data', '-v7');
end
end

function val = to_plain(val, parents)
if isa(val, 'function_handle')
    val = func2str(val);
elseif isa(val, 'containers.Map')
    val = struct('class_', 'containers.Map', ...
        'keys', {{to_plain(val.keys, parents)}}, ...
        'values', {{to_plain(val.values, parents)}});
    val.keys = val.keys{1}; val.values = val.values{1};
elseif isstruct(val)
    names = fieldnames(val);
    for i = 1:numel(val)
        for n = 1:numel(names)
            item = val(i).(names{n});
            % Skip simple values, as reassigning them is slow
            if isobject(item) || isstruct(item) || iscell(item) || ...
                    isa(item, 'function_handle')
                val(i).(names{n}) = to_plain(item, parents);
            end
        end
    end
elseif iscell(val)
    for i = 1:numel(val), val{i} = to_plain(val{i}, parents); end
elseif isa(val, 'table')
    s = struct('class_', 'table');
    names = val.Properties.VariableNames;
    for n = 1:numel(names)
        s.(names{n}) = to_plain(val.(names{n}), parents);
    end
    val = s;
elseif isstring(val) || isa(val, 'datetime') || isa(val, 'duration')
    val = cellstr(val);
elseif isobject(val)
    val = object_to_struct(val, parents);
end
end

function s = object_to_struct(obj, parents)
class_name = class(obj);
if isempty(obj), s = []; return; end
obj = obj(1);
if any(cellfun(@(p) isa(p, 'handle') && isequal(class(p), class_name) && ...
        p == obj, parents))
    s = ['<', class_name, '>']; % avoid infinite recursion
    return
end
s = struct('class_', class_name);
if isprop(obj, 'recovered_data') % DISCO
    recovered = to_plain(obj.recovered_data, [parents, {obj}]);
    names = fieldnames(recovered);
    for n = 1:numel(names), s.(names{n}) = recovered.(names{n}); end
    return
end
props = metaclass(obj).PropertyList;
for p = 1:numel(props)
    if props(p).Transient || props(p).Dependent || props(p).Constant || ...
            ~isequal(props(p).GetAccess, 'public')
        continue
    end
    s.(props(p).Name) = to_plain(obj.(props(p).Name), [parents, {obj}]);
end
% Private properties that are required have public equivalents
if isa(obj, 'babyExperiment')
    s.id_val = obj.id;
    s.babyBrain_val = to_plain(obj.babyBrain, [parents, {obj}]);
elseif isa(obj, 'BabyBrain')
    s.config_val = to_plain(obj.config, [parents, {obj}]);
elseif isa(obj, 'BabyConfig')
    for name = {'camera', 'channel', 'zoom', 'nstacks', 'zstacks'}
        s.(name{1}) = obj.(name{1});
    end
end
end
