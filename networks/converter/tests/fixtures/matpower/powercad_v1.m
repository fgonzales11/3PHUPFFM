function [baseMVA, bus, gen, branch, areas, gencost] = powercad_v1
%POWERCAD_V1  5-bus 138 kV case in MATPOWER's version 1 format, written for
%   PowerCAD's tests: separate output variables, an areas matrix, and
%   piecewise-linear and polynomial generator costs.

%% MATPOWER Case Format : Version 1

%%-----  Power Flow Data  -----%%
%% system MVA base
baseMVA = 100;

%% bus data
%	bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
bus = [
	1	3	0	0	0	0	1	1.04	0	138	1	1.1	0.9;
	2	2	30	10	0	0	1	1.02	0	138	1	1.1	0.9;
	3	1	70	25	0	0	1	1	0	138	1	1.1	0.9;
	4	2	20	5	0	0	1	1.01	0	138	1	1.1	0.9;
	5	1	55	18	0	8	1	1	0	138	1	1.1	0.9;
];

%% generator data
%	bus	Pg	Qg	Qmax	Qmin	Vg	mBase	status	Pmax	Pmin
gen = [
	1	0	0	120	-60	1.04	100	1	200	20;
	2	60	0	50	-30	1.02	100	1	90	10;
	4	40	0	40	-20	1.01	100	1	60	5;
];

%% branch data
%	fbus	tbus	r	x	b	rateA	rateB	rateC	ratio	angle	status
branch = [
	1	2	0.02	0.08	0.06	120	120	120	0	0	1;
	1	3	0.03	0.12	0.05	100	100	100	0	0	1;
	2	3	0.025	0.10	0.04	100	100	100	0	0	1;
	3	4	0.015	0.07	0.03	100	100	100	0	0	1;
	4	5	0.03	0.11	0.04	80	80	80	0	0	1;
	2	5	0.04	0.13	0.05	80	80	80	0	0	1;
];

%%-----  OPF Data  -----%%
%% area data
%	area	refbus
areas = [
	1	1;
];

%% generator cost data
%	1	startup	shutdown	n	x1	y1	...	xn	yn
%	2	startup	shutdown	n	c(n-1)	...	c0
gencost = [
	1	0	0	3	20	600	100	2600	200	5400;
	1	0	0	2	10	350	90	2900	0	0;
	2	0	0	3	0.03	18	40	0	0	0;
];
