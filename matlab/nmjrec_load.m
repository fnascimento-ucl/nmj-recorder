function rec = nmjrec_load(file)
%NMJREC_LOAD  Read an NMJ Recorder file (.h5) in physical units.
%
%   rec = nmjrec_load('m12_f01_EPP_001.h5')
%
%   rec.mode           'continuous' (gap-free, MEPPs) or 'episodic' (sweeps, EPPs)
%   rec.fs             sample rate per channel, Hz
%   rec.t              time of each sample, s (column); within the sweep for episodic files
%   rec.data           continuous: [samples x channels]
%                      episodic:   [samples x channels x sweeps]
%   rec.channels       struct array: name, units, role, adc, scale, offset, time_offset_s
%   rec.sweep_start_s  start of each sweep, s from the start of the recording (episodic)
%   rec.stim_s         nerve stimulus onsets, s, corrected for the measured DAC-to-ADC delay:
%                      within the sweep (episodic) or every onset in the file (continuous)
%   rec.pulse_s        onsets of the current test pulses (resistance test), same convention
%   rec.dac_wave       command waveform, V [samples x outputs] (empty if there was no stimulus)
%   rec.protocol, rec.meta, rec.rig, rec.device    settings stored with the recording
%   rec.notes          table with time_s and text
%   rec.analysis       results saved from the review window, one table per analysis
%                      (rec.analysis.mepp, rec.analysis.epp, rec.analysis.resistance) and their
%                      summaries (rec.analysis.mepp_summary, ...)
%
%   Channels are sampled one after another; channel k is rec.channels(k).time_offset_s
%   later than rec.t. Example:
%
%       rec = nmjrec_load(file);
%       vm = rec.data(:, strcmp({rec.channels.role}, 'vm'), :);
%       plot(rec.t * 1e3, squeeze(vm)); xlabel('ms'); ylabel('mV'); xline(rec.stim_s * 1e3, ':');

    file = char(file);
    att = @(loc, name) h5readatt(file, loc, name);
    if ~strcmp(txt(att('/', 'format')), 'nmjrec')
        error('nmjrec_load:format', '%s is not an NMJ Recorder file.', file);
    end
    info = h5info(file);

    rec = struct();
    rec.file = file;
    rec.mode = txt(att('/', 'mode'));
    rec.fs = double(att('/', 'sample_rate_hz'));
    rec.created = txt(att('/', 'created'));
    rec.software = txt(att('/', 'software'));
    rec.protocol = decode(att('/', 'protocol_json'));
    rec.meta = decode(att('/', 'meta_json'));
    rec.rig = decode(att('/', 'rig_json'));
    rec.device = decode(att('/', 'device_json'));

    n = double(att('/channels', 'count'));
    ch = struct('name', {}, 'units', {}, 'role', {}, 'adc', {}, 'scale', {}, 'offset', {}, 'time_offset_s', {});
    for i = 1:n
        k = i - 1;
        ch(i).name = txt(att('/channels', sprintf('name_%d', k)));
        ch(i).units = txt(att('/channels', sprintf('units_%d', k)));
        ch(i).role = txt(att('/channels', sprintf('role_%d', k)));
        ch(i).adc = double(att('/channels', sprintf('adc_%d', k)));
        ch(i).scale = double(att('/channels', sprintf('scale_%d', k)));
        ch(i).offset = double(att('/channels', sprintf('offset_%d', k)));
        ch(i).time_offset_s = double(att('/channels', sprintf('time_offset_s_%d', k)));
    end
    rec.channels = ch;

    % MATLAB reads HDF5 dimensions in reverse order.
    raw = h5read(file, '/raw');
    episodic = strcmp(rec.mode, 'episodic');
    if episodic
        data = double(permute(raw, [2 1 3]));   % [channels, samples, sweeps] -> [samples, channels, sweeps]
    else
        data = double(raw.');                   % [channels, samples] -> [samples, channels]
    end
    for i = 1:n
        data(:, i, :) = data(:, i, :) * ch(i).scale - ch(i).offset;
    end
    rec.data = data;
    rec.t = (0:size(data, 1) - 1).' / rec.fs;

    rec.sweep_start_s = [];
    if has(info, 'sweep_start_s')
        rec.sweep_start_s = rd(file, '/sweep_start_s');
    end

    % Pulse times are stored per output. An analogue output in nA is the amplifier's current
    % command (resistance test pulses); any other output triggers the nerve stimulator.
    rec.stim_s = zeros(0, 1);
    rec.pulse_s = zeros(0, 1);
    rec.dac_wave = [];
    stim = group(info, '/stim');
    if ~isempty(stim) && ~isempty(stim.Datasets)
        outputs = cellstr(string(decode(att('/stim', 'outputs'))));
        current = current_outputs(rec.rig);
        names = {stim.Attributes.Name};
        for i = 1:numel(outputs)
            dset = sprintf('times_s_%d', i - 1);
            if ~any(strcmp({stim.Datasets.Name}, dset))
                continue
            end
            t = rd(file, ['/stim/' dset]) + double(att('/stim', 'latency_s'));
            if ~episodic && any(strcmp(names, 'period_s'))
                period = double(att('/stim', 'period_s'));
                dur = size(data, 1) / rec.fs;
                k = 0:ceil(dur / period) - 1;
                t = reshape(t(:) + k * period, [], 1);
                t = t(t < dur);
            end
            if any(strcmp(current, outputs{i}))
                rec.pulse_s = sort([rec.pulse_s; t(:)]);
            elseif isempty(rec.stim_s)
                rec.stim_s = sort(t(:));
            end
        end
    end
    if has(info, 'dac_wave')
        rec.dac_wave = double(h5read(file, '/dac_wave')).';
    end

    rec.notes = table(zeros(0, 1), strings(0, 1), 'VariableNames', {'time_s', 'text'});
    if ~isempty(group(info, '/notes'))
        tn = rd(file, '/notes/time_s');
        if ~isempty(tn)
            rec.notes = table(tn(:), reshape(string(h5read(file, '/notes/text')), [], 1), ...
                'VariableNames', {'time_s', 'text'});
        end
    end

    rec.analysis = struct();
    an = group(info, '/analysis');
    if ~isempty(an)
        for g = reshape(an.Groups, 1, [])
            parts = strsplit(g.Name, '/');
            name = matlab.lang.makeValidName(parts{end});
            tab = table();
            for d = reshape(g.Datasets, 1, [])
                tab.(matlab.lang.makeValidName(d.Name)) = column(file, [g.Name '/' d.Name]);
            end
            rec.analysis.(name) = tab;
            s = struct();
            for a = reshape(g.Attributes, 1, [])
                v = a.Value;
                if iscell(v) || isstring(v) || ischar(v)
                    v = txt(v);
                else
                    v = double(v);
                end
                s.(matlab.lang.makeValidName(a.Name)) = v;
            end
            rec.analysis.([name '_summary']) = s;
        end
    end
end


function names = current_outputs(rig)
    % Names of the outputs that drive the amplifier's current command.
    names = {};
    if ~isfield(rig, 'outputs') || isempty(rig.outputs)
        return
    end
    outs = rig.outputs;
    if ~iscell(outs)
        outs = num2cell(outs);
    end
    for k = 1:numel(outs)
        o = outs{k};
        if isfield(o, 'kind') && isfield(o, 'units') && strcmp(o.kind, 'analog') && strcmpi(strtrim(o.units), 'nA')
            names{end + 1} = o.name; %#ok<AGROW>
        end
    end
end

function s = txt(v)
    % HDF5 strings arrive as char, string or a one-element cell depending on how they were stored.
    if iscell(v)
        v = v{1};
    end
    s = char(string(v));
end

function s = decode(v)
    s = jsondecode(txt(v));
end

function x = rd(file, name)
    % Empty datasets cannot be read with h5read.
    d = h5info(file, name);
    if prod(d.Dataspace.Size) == 0
        x = zeros(0, 1);
    else
        x = double(h5read(file, name));
    end
end

function col = column(file, name)
    % One column of a result table: numbers, or text for anything stored as text.
    d = h5info(file, name);
    if prod(d.Dataspace.Size) == 0
        col = zeros(0, 1);
        return
    end
    v = h5read(file, name);
    if isnumeric(v) || islogical(v)
        col = double(v(:));
    else
        col = reshape(string(v), [], 1);
        if all(ismember(col, ["TRUE", "FALSE"]))   % true/false written by older versions
            col = double(col == "TRUE");
        end
    end
end

function g = group(info, name)
    g = [];
    for k = 1:numel(info.Groups)
        if strcmp(info.Groups(k).Name, name)
            g = info.Groups(k);
            return
        end
    end
end

function tf = has(info, name)
    tf = ~isempty(info.Datasets) && any(strcmp({info.Datasets.Name}, name));
end
