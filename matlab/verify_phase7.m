
% PHASE 7: INDEPENDENT MATLAB VERIFICATION

clear;
clc;

fprintf('\nPHASE 7 MATLAB VERIFICATION\n');
fprintf('===========================\n');

%% 1. Import Python data

signals = readtable('verification_signals.csv');

pythonMetrics = readtable('python_expected_metrics.csv');

pythonConv = readtable('python_convolution.csv');

t = signals.time;
x = signals.reference;

Fs = 1000;
N = length(x);

%% 2. Verify sine wave generation

xMatlab = sin(2*pi*5*t);

generationError = max(abs(x - xMatlab));

%% 3. Verify amplitude scaling

scaledMatlab = 2*x;

scalingError = max(abs( ...
    signals.scaled - scaledMatlab));

%% 4. Verify time shifting

shiftedMatlab = zeros(size(x));

shiftedMatlab(11:end) = x(1:end-10);

shiftError = max(abs( ...
    signals.shifted - shiftedMatlab));

%% 5. Verify linear convolution

a = [1 2 3];
b = [2 1];

convMatlab = conv(a,b);

convPython = pythonConv.python_convolution';

convolutionError = max(abs( ...
    convMatlab - convPython));

%% 6. Calculate similarity metrics

% Reference minus candidate
errorSignal = x - scaledMatlab;

mseValue = mean(errorSignal.^2);

rmseValue = sqrt(mseValue);

maeValue = mean(abs(errorSignal));

R = corrcoef(x,scaledMatlab);

pearsonValue = R(1,2);

cosineValue = dot(x,scaledMatlab) / ...
    (norm(x)*norm(scaledMatlab));

snrValue = 10*log10( ...
    mean(x.^2)/mean(errorSignal.^2));

%% 7. Verify cross-correlation lag

% Convolution with reversed candidate calculates
% the full cross-correlation without xcorr toolbox.

correlation = conv(x,flipud(shiftedMatlab));

lags = -(length(shiftedMatlab)-1): ...
    (length(x)-1);

[~,peakIndex] = max(correlation);

correlationLag = lags(peakIndex);

% Correction shift to apply to the candidate
correctionLag = correlationLag;

%% 8. Verify FFT

X = fft(x);

twoSided = abs(X/N);

oneSided = twoSided(1:floor(N/2)+1);

if mod(N,2) == 0
    oneSided(2:end-1) = ...
        2*oneSided(2:end-1);
else
    oneSided(2:end) = ...
        2*oneSided(2:end);
end

frequency = Fs*(0:floor(N/2))/N;

[fftMagnitude,peakIndex] = max(oneSided);

fftFrequency = frequency(peakIndex);

%% 9. Compare Python and MATLAB metrics

matlabValues = [
    mseValue;
    rmseValue;
    maeValue;
    pearsonValue;
    cosineValue;
    snrValue;
    fftFrequency;
    fftMagnitude;
    correlationLag;
    correctionLag
];

pythonValues = pythonMetrics.python_value;

difference = abs(matlabValues-pythonValues);

comparison = table( ...
    string(pythonMetrics.metric), ...
    pythonValues, ...
    matlabValues, ...
    difference, ...
    'VariableNames', ...
    {'Metric','Python','MATLAB','Difference'});

fprintf('\nMETRIC COMPARISON\n');

disp(comparison);

%% 10. Operation verification

fprintf('\nOPERATION ERRORS\n');

fprintf('Signal generation: %.12g\n',generationError);

fprintf('Amplitude scaling: %.12g\n',scalingError);

fprintf('Time shifting: %.12g\n',shiftError);

fprintf('Convolution: %.12g\n',convolutionError);

%% 11. Final verification

tolerance = 1e-9;

metricsPass = all(difference < tolerance);

operationsPass = ...
    generationError < tolerance && ...
    scalingError < tolerance && ...
    shiftError < tolerance && ...
    convolutionError < tolerance;

if metricsPass && operationsPass

    fprintf('\n================================\n');
    fprintf('ALL MATLAB VERIFICATION PASSED!\n');
    fprintf('================================\n');

else

    fprintf('\nVERIFICATION NEEDS INVESTIGATION.\n');

end

%% 12. Export verification results

writetable( ...
    comparison, ...
    'matlab_verification_results.csv');

fprintf('\nResults saved successfully.\n');
