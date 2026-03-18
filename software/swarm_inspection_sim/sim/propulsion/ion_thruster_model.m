classdef IonThrusterModel < handle
% IONTHRUSTERMODEL  RF ion thruster with warmup dynamics and xenon depletion.
%
%   Simulates a BIT-3 class RF ion thruster including thermal warmup
%   transient, thrust-vs-power curve, specific impulse, xenon mass flow,
%   and propellant depletion.
%
%   Usage:
%       thr = IonThrusterModel();
%       thr.is_on = true;
%       [thrust, mdot] = thr.step(0.8, 0.01);

    properties
        % BIT-3 class parameters
        max_thrust    = 1.1e-3;   % N
        max_power     = 12;       % W
        nominal_isp   = 2150;     % s
        warmup_tau    = 30;       % s (thermal time constant)
        min_throttle  = 0.1;      % fraction

        % State
        thermal_state = 0;        % 0 = cold, 1 = hot
        xe_mass       = 0.5;      % kg remaining
        is_on         = false;
    end

    methods
        function [thrust, mdot] = step(obj, throttle_cmd, dt)
        % STEP  Advance thruster state by dt seconds.
        %
        %   [thrust, mdot] = step(throttle_cmd, dt)
        %
        %   Inputs:
        %       throttle_cmd : 0..1 throttle command
        %       dt           : timestep (s)
        %
        %   Outputs:
        %       thrust : instantaneous thrust (N)
        %       mdot   : xenon mass flow rate (kg/s)

            g0 = 9.80665;

            % Warmup dynamics (1st-order thermal lag)
            obj.thermal_state = obj.thermal_state + ...
                (double(obj.is_on) - obj.thermal_state) * (dt / obj.warmup_tau);

            % Effective throttle gated by thermal state
            eff_throttle = throttle_cmd * obj.thermal_state;
            eff_throttle = max(eff_throttle, obj.min_throttle * double(obj.is_on));

            % Thrust and mass flow
            thrust = eff_throttle * obj.max_thrust;
            mdot   = thrust / (obj.nominal_isp * g0);

            % Deplete xenon
            obj.xe_mass = obj.xe_mass - mdot * dt;
            if obj.xe_mass <= 0
                thrust = 0;
                mdot   = 0;
                obj.is_on = false;
                obj.xe_mass = 0;
                fprintf('[WARN] Thruster xenon depleted.\n');
            end
        end
    end
end
