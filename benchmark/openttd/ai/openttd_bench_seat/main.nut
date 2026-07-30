/*
 * OpenTTD-Bench "seat" AI.
 *
 * Founds a company by existing, then sleeps forever. See info.nut for why this is
 * necessary. Deliberately the shortest AI that can be written: every line of
 * behaviour here would be a second agent competing for the same company.
 */

class OpenTTDBenchSeat extends AIController {
    function Start();
}

function OpenTTDBenchSeat::Start() {
    AICompany.SetName("OpenTTD-Bench");
    AICompany.SetPresidentName("Benchmark Agent");
    AILog.Info("seat taken; the GameScript bridge drives this company from here");

    /* A long sleep rather than a tight loop: the AI must consume as little of the
     * server's script budget as possible, because the GameScript shares it and the
     * GameScript is the one doing real work. */
    while (true) {
        this.Sleep(10000);
    }
}

/* No savegame state: the company is the state, and OpenTTD owns that. */
function OpenTTDBenchSeat::Save() { return {}; }
function OpenTTDBenchSeat::Load(version, data) { }
