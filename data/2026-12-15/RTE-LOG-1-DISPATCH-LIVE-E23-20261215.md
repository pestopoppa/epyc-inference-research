# Prompt layout reuse report

Records 10009, with blocks 3404, analysed requests 3404 (window 50). Units: characters of the rendered prompt; block-granular, typed blocks only.

## Reuse by kind, role, source (share of characters)

| kind | role | source | chars | first | prefix_repeat (not ours) | moved_repeat | pred_repeat |
|---|---|---|---|---|---|---|---|
| context | architect_general | unlabelled | 1284 | 100.0% | 0.0% | 0.0% | 0.0% |
| context | coder_escalation | autopilot | 939 | 68.4% | 0.0% | 31.6% | 0.0% |
| context | coder_escalation | unlabelled | 11632 | 70.9% | 3.9% | 20.8% | 4.4% |
| context | frontdoor | autopilot | 840 | 76.4% | 0.0% | 11.8% | 11.8% |
| context | frontdoor | unlabelled | 6471 | 90.8% | 0.0% | 9.2% | 0.0% |
| rules | architect_critic | autopilot | 6970 | 100.0% | 0.0% | 0.0% | 0.0% |
| rules | architect_general | autopilot | 6970 | 0.0% | 0.0% | 100.0% | 0.0% |
| rules | architect_general | unlabelled | 25834 | 39.1% | 60.9% | 0.0% | 0.0% |
| rules | coder_escalation | autopilot | 97580 | 0.0% | 100.0% | 0.0% | 0.0% |
| rules | coder_escalation | unlabelled | 619356 | 1.8% | 94.7% | 3.5% | 0.0% |
| rules | frontdoor | autopilot | 766700 | 0.0% | 100.0% | 0.0% | 0.0% |
| rules | frontdoor | unlabelled | 731816 | 1.5% | 95.6% | 2.9% | 0.0% |
| state | architect_critic | autopilot | 62 | 100.0% | 0.0% | 0.0% | 0.0% |
| state | architect_general | autopilot | 62 | 100.0% | 0.0% | 0.0% | 0.0% |
| state | architect_general | unlabelled | 2637 | 86.4% | 13.6% | 0.0% | 0.0% |
| state | coder_escalation | autopilot | 868 | 42.9% | 57.1% | 0.0% | 0.0% |
| state | coder_escalation | unlabelled | 38974 | 85.0% | 11.8% | 3.2% | 0.0% |
| state | frontdoor | autopilot | 8446 | 39.0% | 56.6% | 4.4% | 0.0% |
| state | frontdoor | unlabelled | 39430 | 82.9% | 13.3% | 3.7% | 0.0% |
| system | architect_critic | autopilot | 574 | 100.0% | 0.0% | 0.0% | 0.0% |
| system | architect_general | autopilot | 574 | 0.0% | 100.0% | 0.0% | 0.0% |
| system | architect_general | unlabelled | 2722 | 34.2% | 65.8% | 0.0% | 0.0% |
| system | coder_escalation | autopilot | 8036 | 0.0% | 100.0% | 0.0% | 0.0% |
| system | coder_escalation | unlabelled | 63366 | 2.4% | 97.6% | 0.0% | 0.0% |
| system | frontdoor | autopilot | 63140 | 0.0% | 100.0% | 0.0% | 0.0% |
| system | frontdoor | unlabelled | 70974 | 1.9% | 98.1% | 0.0% | 0.0% |
| task | architect_critic | autopilot | 2236 | 100.0% | 0.0% | 0.0% | 0.0% |
| task | architect_critic | benchmark | 112665 | 99.2% | 0.8% | 0.0% | 0.0% |
| task | architect_critic | unlabelled | 418905 | 83.5% | 16.5% | 0.0% | 0.0% |
| task | architect_general | autopilot | 62239 | 51.0% | 49.0% | 0.0% | 0.0% |
| task | architect_general | benchmark | 115165 | 100.0% | 0.0% | 0.0% | 0.0% |
| task | architect_general | unlabelled | 96774 | 83.8% | 14.4% | 1.3% | 0.5% |
| task | coder_escalation | autopilot | 749569 | 74.8% | 24.8% | 0.4% | 0.0% |
| task | coder_escalation | benchmark | 114879 | 99.2% | 0.8% | 0.0% | 0.0% |
| task | coder_escalation | unlabelled | 84103 | 49.9% | 24.9% | 24.4% | 0.8% |
| task | frontdoor | autopilot | 21971890 | 37.8% | 61.5% | 0.7% | 0.0% |
| task | frontdoor | benchmark | 141032 | 80.5% | 19.5% | 0.0% | 0.0% |
| task | frontdoor | unlabelled | 3576351 | 96.5% | 3.0% | 0.4% | 0.0% |
| task | ingest_long_context | autopilot | 356678 | 85.7% | 14.3% | 0.0% | 0.0% |
| task | ingest_long_context | benchmark | 114879 | 99.2% | 0.8% | 0.0% | 0.0% |
| task | worker_general | autopilot | 12041 | 100.0% | 0.0% | 0.0% | 0.0% |
| task | worker_general | benchmark | 227904 | 50.0% | 50.0% | 0.0% | 0.0% |
| task | worker_general | unlabelled | 19544 | 100.0% | 0.0% | 0.0% | 0.0% |
| tool_output | architect_general | unlabelled | 3001 | 78.8% | 10.6% | 10.6% | 0.0% |
| tool_output | coder_escalation | autopilot | 1831 | 29.9% | 0.0% | 47.5% | 22.6% |
| tool_output | coder_escalation | unlabelled | 18650 | 44.9% | 8.2% | 40.3% | 6.7% |
| tool_output | frontdoor | autopilot | 4525 | 61.5% | 0.0% | 28.4% | 10.1% |
| tool_output | frontdoor | unlabelled | 11997 | 48.0% | 6.0% | 42.6% | 3.5% |
| tools | architect_critic | autopilot | 1288 | 100.0% | 0.0% | 0.0% | 0.0% |
| tools | architect_general | autopilot | 1503 | 100.0% | 0.0% | 0.0% | 0.0% |
| tools | architect_general | unlabelled | 14245 | 28.6% | 71.4% | 0.0% | 0.0% |
| tools | coder_escalation | autopilot | 20182 | 0.0% | 100.0% | 0.0% | 0.0% |
| tools | coder_escalation | unlabelled | 264840 | 4.2% | 95.8% | 0.0% | 0.0% |
| tools | frontdoor | autopilot | 160600 | 0.0% | 100.0% | 0.0% | 0.0% |
| tools | frontdoor | unlabelled | 259565 | 3.9% | 95.8% | 0.4% | 0.0% |

## Per request (role, source)

| role | source | requests | distinct chunks/req | chunk len median | plain prefix | reconstructible | gain |
|---|---|---|---|---|---|---|---|
| architect_critic | autopilot | 2 | 0.00 | - | 0.0% | 0.0% | 0.0% |
| architect_critic | benchmark | 93 | 0.00 | - | 5.4% | 5.4% | 0.0% |
| architect_critic | unlabelled | 190 | 0.00 | - | 13.2% | 13.2% | 0.0% |
| architect_general | autopilot | 82 | 0.00 | - | 30.5% | 30.5% | 0.0% |
| architect_general | benchmark | 91 | 0.00 | - | 0.0% | 0.0% | 0.0% |
| architect_general | unlabelled | 41 | 0.00 | - | 21.9% | 21.9% | 0.0% |
| coder_escalation | autopilot | 191 | 0.00 | - | 22.2% | 22.2% | 0.0% |
| coder_escalation | benchmark | 95 | 0.00 | - | 5.3% | 5.3% | 0.0% |
| coder_escalation | unlabelled | 196 | 0.00 | - | 72.1% | 72.1% | 0.0% |
| frontdoor | autopilot | 1558 | 0.00 | - | 6.3% | 6.3% | 0.0% |
| frontdoor | benchmark | 148 | 0.00 | - | 39.2% | 39.2% | 0.0% |
| frontdoor | unlabelled | 427 | 0.00 | - | 37.2% | 37.2% | 0.0% |
| ingest_long_context | autopilot | 7 | 0.00 | - | 14.3% | 14.3% | 0.0% |
| ingest_long_context | benchmark | 95 | 0.00 | - | 5.3% | 5.3% | 0.0% |
| worker_general | autopilot | 3 | 0.00 | - | 0.0% | 0.0% | 0.0% |
| worker_general | benchmark | 180 | 0.00 | - | 50.0% | 50.0% | 0.0% |
| worker_general | unlabelled | 5 | 0.00 | - | 0.0% | 0.0% | 0.0% |
