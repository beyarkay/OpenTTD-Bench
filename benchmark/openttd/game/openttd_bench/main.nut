/*
 * OpenTTD-Bench GameScript bridge.
 *
 * Protocol, admin <-> GameScript:
 *
 *   admin -> GS   Chunked JSON, because OpenTTD caps one admin->GS payload at
 *                 1450 bytes. Each chunk is {"t":"chunk","i":<index>,"n":<total>,
 *                 "d":"<fragment>"}. The GS concatenates fragments in index order
 *                 and parses once the last one arrives.
 *
 *   GS -> admin   GSAdmin.Send() is capped at 1450 bytes of resulting JSON, so
 *                 outgoing state is also chunked the same way. The Python side
 *                 reassembles.
 *
 * Commands the admin may send once reassembled:
 *
 *   {"cmd":"ping"}                    reply "pong"
 *   {"cmd":"state"}                   the current observation, minus terrain
 *   {"cmd":"terrain","y0":N,"rows":M} terrain rows N..N+M-1, so a large map does
 *                                     not have to fit in one reply
 *   {"cmd":"actions","batch":[..]}    execute actions in order, reply per action
 *   {"cmd":"advance","days":30}       let simulated time run, then reply
 *
 * Three things about this file are load-bearing and were each learned the hard
 * way against a real 14.1 build:
 *
 *   1. An admin-port event yields its payload from GetObject(). Using the value
 *      Convert() returns looks right and silently matches nothing, so the bridge
 *      appears to hang rather than to fail.
 *   2. The bridge starts with the map, before any admin client can have connected,
 *      so a single "ready" announcement is sent into a void. It re-announces until
 *      something answers.
 *   3. State and actions both run inside GSCompanyMode. Outside it, the *List
 *      classes are not scoped to a company and the construction calls have no
 *      company to charge, so state comes back wrong and every build fails.
 *
 * Squirrel in OpenTTD has no JSON library, so encoding is written out by hand.
 * Every section is wrapped in try/catch and reports its own failure text: without
 * that, one wrong API name kills the script and the harness just waits forever.
 */

const CHUNK_LIMIT = 1200;       // Leaves room for the envelope inside OpenTTD's 1450.
const MAX_OPS_PER_TICK = 6;     // Bounded work per tick so the server stays responsive.
const READY_REPEAT_TICKS = 10;  // Re-announce readiness until the harness answers.
const MAX_TERRAIN_ROWS = 24;    // Rows per terrain reply; bounds one payload.
const MAX_DEMOLISH_TILES = 400; // Tiles one Demolish may clear; bounds a careless rectangle.
const PATHFINDER_STEPS_PER_SLICE = 500;  // A* iterations per FindPath call.
const PATHFINDER_SLICES = 60;            // Slices before ConnectRoad gives up.

/* OpenTTD's own road pathfinder, fetched by scripts/fetch_script_libraries.py.
 *
 * Laying road as straight segments does not work on a real map: a segment fails
 * if any tile on it is occupied, and towns, trees and existing road are
 * everywhere. Measured over three episodes before this existed, 45 of 73 road
 * builds failed and no route was ever completed. The game ships a pathfinder for
 * exactly this; the wiki's own note is that writing one correctly is hard. */
import("pathfinder.road", "RoadPathFinder", 4);

class OpenTTDBenchBridge extends GSController {
    company_id = 0;
    log_level = 1;
    inbox = null;          // Partial chunk assembly: index -> fragment
    inbox_expected = 0;
    pending = null;        // Parsed commands awaiting execution
    advance_until = 0;     // Date to run to, for "advance"
    seq = 0;               // Reply sequence number
    greeted = false;       // Whether the harness has sent us anything yet
    failures = null;       // Per-section extraction failures, reported in state

    constructor() {
        inbox = {};
        pending = [];
        failures = [];
    }
}

function OpenTTDBenchBridge::Start() {
    company_id = GSController.GetSetting("company_id");
    log_level = GSController.GetSetting("log_level");
    Log(1, "bridge started for company " + company_id);

    local announcements = 0;
    while (true) {
        HandleEvents();
        ProcessPending();
        if (!greeted) {
            announcements = announcements + 1;
            if (announcements % READY_REPEAT_TICKS == 1) {
                Reply("{\"t\":\"ready\",\"company\":" + company_id + "}");
            }
        }
        this.Sleep(1);
    }
}

function OpenTTDBenchBridge::Log(level, message) {
    if (log_level >= level) GSLog.Info("[bench] " + message);
}

/* ------------------------------------------------------------------ */
/* Transport                                                          */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::Reply(json_text) {
    /* Chunk outgoing payloads: GSAdmin.Send silently fails above 1450 bytes of
     * resulting JSON, which would look like a hang rather than an error. */
    local total = json_text.len();
    local chunks = (total + CHUNK_LIMIT - 1) / CHUNK_LIMIT;
    if (chunks < 1) chunks = 1;
    seq = seq + 1;

    for (local index = 0; index < chunks; index++) {
        local start = index * CHUNK_LIMIT;
        local length = total - start;
        if (length > CHUNK_LIMIT) length = CHUNK_LIMIT;
        local fragment = (length > 0) ? json_text.slice(start, start + length) : "";
        GSAdmin.Send({
            t = "chunk",
            seq = seq,
            i = index,
            n = chunks,
            d = fragment
        });
    }
}

function OpenTTDBenchBridge::HandleEvents() {
    while (GSEventController.IsEventWaiting()) {
        local event = GSEventController.GetNextEvent();
        if (event == null) continue;
        if (event.GetEventType() != GSEvent.ET_ADMIN_PORT) continue;

        /* Convert() casts the base event; GetObject() is what actually yields the
         * JSON the admin sent, decoded into a Squirrel table. Using the converted
         * event directly looks plausible and silently never matches anything. */
        local admin_event = GSEventAdminPort.Convert(event);
        if (admin_event == null) continue;
        local payload = admin_event.GetObject();
        if (payload == null) continue;
        AcceptChunk(payload);
    }
}

function OpenTTDBenchBridge::AcceptChunk(payload) {
    /* The admin side always chunks, even for a one-chunk message, so there is a
     * single code path here rather than two that can disagree. */
    if (!("t" in payload) || payload.t != "chunk") {
        Log(1, "ignoring payload without a chunk envelope");
        return;
    }
    local index = payload.i;
    local total = payload.n;
    inbox_expected = total;
    inbox[index] <- payload.d;

    if (inbox.len() < inbox_expected) return;

    local assembled = "";
    for (local i = 0; i < inbox_expected; i++) {
        if (!(i in inbox)) {
            Log(1, "chunk " + i + " missing; discarding partial command");
            inbox = {};
            inbox_expected = 0;
            return;
        }
        assembled = assembled + inbox[i];
    }
    inbox = {};
    inbox_expected = 0;

    greeted = true;  /* Someone is listening; stop re-announcing readiness. */
    local command = ParseCommand(assembled);
    if (command != null) pending.push(command);
}

/* ------------------------------------------------------------------ */
/* Command dispatch                                                   */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::ProcessPending() {
    if (advance_until > 0) {
        if (GSDate.GetCurrentDate() >= advance_until) {
            advance_until = 0;
            Reply("{\"t\":\"advanced\",\"date\":" + GSDate.GetCurrentDate() + "}");
        }
        return;  /* Never interleave actions with time advancing. */
    }

    local budget = MAX_OPS_PER_TICK;
    while (pending.len() > 0 && budget > 0) {
        local command = pending.remove(0);
        Dispatch(command);
        budget = budget - 1;
    }
}

function OpenTTDBenchBridge::Dispatch(command) {
    /* Any error in here used to kill the GameScript outright. A single malformed
     * command -- a missing field, a bad tile -- ended the episode, and the
     * harness could only see a bridge that had stopped answering. A command the
     * bridge cannot carry out is a normal event and must be reported as one. */
    try {
        DispatchCommand(command);
    } catch (error) {
        local verb = ("cmd" in command) ? command.cmd : "?";
        Log(1, "command '" + verb + "' failed: " + error);
        Reply("{\"t\":\"error\",\"cmd\":\"" + Escape("" + verb) +
              "\",\"message\":\"" + Escape("" + error) + "\"}");
    }
}

function OpenTTDBenchBridge::DispatchCommand(command) {
    local verb = ("cmd" in command) ? command.cmd : "";
    switch (verb) {
        case "ping":
            Reply("{\"t\":\"pong\"}");
            break;
        case "state":
            Reply(BuildState());
            break;
        case "terrain":
            Reply(BuildTerrain(
                ("y0" in command) ? command.y0 : 0,
                ("rows" in command) ? command.rows : MAX_TERRAIN_ROWS
            ));
            break;
        /* What does the game think is produced and accepted around a tile?
         * Answers "is this station really in an industry's catchment" directly
         * instead of inferring it from distance -- which is how a station named
         * after a coal mine turned out to collect no coal for four months. */
        /* Takes x and y as separate integers, not a [x,y] pair. The command
         * reader below handles the grammar the harness actually sends, and every
         * other command passes plain integers at the top level -- arrays appear
         * only inside the objects in an "actions" batch. A command with a
         * top-level array parses to nothing and is dropped in silence, which
         * looks exactly like a bridge that is ignoring you. */
        case "probe":
            Reply(ProbeTile(GSMap.GetTileIndex(command.x, command.y),
                            ("radius" in command) ? command.radius : 4));
            break;
        case "advance":
            local days = ("days" in command) ? command.days : 30;
            advance_until = GSDate.GetCurrentDate() + days;
            Log(2, "advancing " + days + " days");
            break;
        case "actions":
            Reply(ExecuteBatch(("batch" in command) ? command.batch : []));
            break;
        default:
            Reply("{\"t\":\"error\",\"message\":\"unknown command\"}");
    }
}

/* ------------------------------------------------------------------ */
/* State extraction                                                   */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::Section(name, method, argument) {
    /* Build one section, converting a Squirrel exception into a reported failure.
     * A crash here would kill the whole script, and a dead script is
     * indistinguishable from a slow one from the harness's point of view.
     *
     * Dispatch is by method name rather than by closure: a closure passed through
     * bindenv(this) resolves its free variables against the instance, so an
     * enclosing local silently becomes "the index 'x' does not exist" at runtime. */
    /* Logged on entry, not just on failure: if a section hangs rather than throws,
     * the last line in the log is the only thing that says which one. */
    Log(2, "section " + name);
    try {
        return this[method](argument);
    } catch (exception) {
        failures.push(name + ": " + exception);
        Log(1, "section " + name + " failed: " + exception);
        return "null";
    }
}

function OpenTTDBenchBridge::BuildState() {
    failures = [];
    local company = GSCompany.ResolveCompanyID(company_id);
    if (company == GSCompany.COMPANY_INVALID) {
        return "{\"t\":\"state\",\"error\":\"company " + company_id +
               " does not exist; the seat AI has not started yet\"}";
    }

    /* Company mode for the whole extraction: the *List classes are scoped to the
     * current company, and outside company mode they are not scoped at all. */
    local mode = GSCompanyMode(company_id);

    local out = "{\"t\":\"state\"";
    out = out + ",\"date\":\"" + DateString() + "\"";
    out = out + ",\"finance\":" + Section("finance", "BuildFinance", company);
    out = out + ",\"map\":" + Section("map", "BuildMap", 0);
    out = out + ",\"vehicles\":" + Section("vehicles", "BuildVehicles", 0);
    out = out + ",\"stations\":" + Section("stations", "BuildStations", 0);
    out = out + ",\"depots\":" + Section("depots", "BuildDepots", 0);
    out = out + ",\"towns\":" + Section("towns", "BuildTowns", 0);
    out = out + ",\"industries\":" + Section("industries", "BuildIndustries", 0);
    out = out + ",\"engines\":" + Section("engines", "BuildEngines", 0);
    out = out + ",\"competitors\":" + Section("competitors", "BuildCompetitors", 0);
    out = out + ",\"cargo\":" + Section("cargo", "BuildCargoTypes", 0);
    out = out + ",\"infrastructure\":" + Section("infrastructure", "BuildInfrastructure", company);
    out = out + ",\"failures\":" + StringArray(failures);
    out = out + "}";

    mode = null;  /* Leave company mode. */
    return out;
}

/* What the company owns, counted by the game rather than inferred.
 *
 * Twenty-six infrastructure and efficiency metrics read these numbers, and until
 * this section existed every one of them rendered as zero in every report --
 * indistinguishable from an agent that built nothing. */
function OpenTTDBenchBridge::BuildInfrastructure(company) {
    local road_tiles = 0;
    /* GSRoadTypeList wants the bitmask of road and tram types to list -- unlike
     * GSRailTypeList, which takes nothing. Calling it bare is "wrong number of
     * parameters", which fails the whole section rather than this one line. */
    local road_types = GSRoadTypeList(GSRoad.ROADTRAMTYPES_ROAD | GSRoad.ROADTRAMTYPES_TRAM);
    for (local type = road_types.Begin(); !road_types.IsEnd(); type = road_types.Next()) {
        road_tiles = road_tiles + GSInfrastructure.GetRoadPieceCount(company, type);
    }

    local rail_tiles = 0;
    local rail_types = GSRailTypeList();
    for (local type = rail_types.Begin(); !rail_types.IsEnd(); type = rail_types.Next()) {
        rail_tiles = rail_tiles + GSInfrastructure.GetRailPieceCount(company, type);
    }

    local kinds = [
        GSInfrastructure.INFRASTRUCTURE_RAIL, GSInfrastructure.INFRASTRUCTURE_SIGNALS,
        GSInfrastructure.INFRASTRUCTURE_ROAD, GSInfrastructure.INFRASTRUCTURE_CANAL,
        GSInfrastructure.INFRASTRUCTURE_STATION, GSInfrastructure.INFRASTRUCTURE_AIRPORT
    ];
    local monthly = 0;
    foreach (kind in kinds) {
        monthly = monthly + GSInfrastructure.GetMonthlyInfrastructureCosts(company, kind);
    }

    local out = "{\"road_tiles\":" + road_tiles;
    out = out + ",\"rail_tiles\":" + rail_tiles;
    out = out + ",\"signals\":" + GSInfrastructure.GetInfrastructurePieceCount(
        company, GSInfrastructure.INFRASTRUCTURE_SIGNALS);
    out = out + ",\"canal_tiles\":" + GSInfrastructure.GetInfrastructurePieceCount(
        company, GSInfrastructure.INFRASTRUCTURE_CANAL);
    out = out + ",\"monthly_cost\":" + monthly;
    return out + "}";
}

function OpenTTDBenchBridge::DateString() {
    local date = GSDate.GetCurrentDate();
    return GSDate.GetYear(date) + "-" + Pad2(GSDate.GetMonth(date)) + "-" +
           Pad2(GSDate.GetDayOfMonth(date));
}

function OpenTTDBenchBridge::BuildFinance(company) {
    local out = "{\"cash\":" + GSCompany.GetBankBalance(company);
    out = out + ",\"loan\":" + GSCompany.GetLoanAmount();
    out = out + ",\"max_loan\":" + GSCompany.GetMaxLoanAmount();
    out = out + ",\"company_value\":" +
          GSCompany.GetQuarterlyCompanyValue(company, GSCompany.CURRENT_QUARTER);
    out = out + ",\"income\":" +
          GSCompany.GetQuarterlyIncome(company, GSCompany.CURRENT_QUARTER);
    out = out + ",\"expenses\":" +
          GSCompany.GetQuarterlyExpenses(company, GSCompany.CURRENT_QUARTER);
    /* Last quarter as well, so the harness can report a completed period rather
     * than a partial one that shrinks as the quarter advances. */
    out = out + ",\"income_last_quarter\":" + GSCompany.GetQuarterlyIncome(company, 1);
    out = out + ",\"expenses_last_quarter\":" + GSCompany.GetQuarterlyExpenses(company, 1);
    return out + "}";
}

function OpenTTDBenchBridge::BuildMap(unused) {
    /* How far a station reaches is a game setting, not a constant: modified
     * catchment gives a truck stop 3 tiles and a train station 4, and turning it
     * off gives every one of them 4. The harness shows the agent the ground within
     * reach of somewhere it could build, so it has to ask rather than assume. */
    local coverage = GSStation.GetCoverageRadius(GSStation.STATION_TRUCK_STOP);
    local train = GSStation.GetCoverageRadius(GSStation.STATION_TRAIN);
    local bus = GSStation.GetCoverageRadius(GSStation.STATION_BUS_STOP);
    if (train > coverage) coverage = train;
    if (bus > coverage) coverage = bus;
    return "{\"width\":" + GSMap.GetMapSizeX() + ",\"height\":" + GSMap.GetMapSizeY() +
           ",\"station_coverage\":" + coverage + "}";
}

function OpenTTDBenchBridge::BuildTerrain(y0, rows) {
    /* Terrain is paged: a 256x256 map is 65k characters, far past one payload, and
     * it is static apart from terraforming -- so the harness fetches it in bands
     * and caches it rather than paying for it every turn. */
    local width = GSMap.GetMapSizeX();
    local height = GSMap.GetMapSizeY();
    if (y0 < 0) y0 = 0;
    if (rows > MAX_TERRAIN_ROWS) rows = MAX_TERRAIN_ROWS;
    local last = y0 + rows;
    if (last > height) last = height;

    local out = "{\"t\":\"terrain\",\"y0\":" + y0 + ",\"height\":" + height +
                ",\"width\":" + width + ",\"rows\":[";
    for (local y = y0; y < last; y++) {
        if (y > y0) out = out + ",";
        local row = "";
        for (local x = 0; x < width; x++) {
            row = row + TerrainCode(GSMap.GetTileIndex(x, y));
        }
        out = out + "\"" + row + "\"";
    }
    return out + "]}";
}

function OpenTTDBenchBridge::TerrainCode(tile) {
    /* One character per tile. Buildability is checked *before* landform, and gets
     * its own code, because those are the two facts an agent needs and conflating
     * them is what made the map unusable.
     *
     * This used to report an unbuildable tile as "R" for ROUGH -- and only when it
     * was also flat, so a house on a slope read as plain "H". An agent planning a
     * route saw ordinary land where a town, a forest or its own road actually was,
     * and its BuildRoad failed with ERR_AREA_NOT_CLEAR. Measured over three
     * episodes, 45 of 73 road builds failed that way, no route was ever completed
     * and no episode earned a penny.
     *
     * Landform below water and blocked is ordered most-restrictive first: a steep
     * slope needs terraforming, any slope raises cost, flat is free. */
    if (GSTile.IsWaterTile(tile)) return "W";
    if (!GSTile.IsBuildable(tile)) return "X";
    if (GSTile.IsSteepSlope(GSTile.GetSlope(tile))) return "M";
    if (GSTile.GetSlope(tile) != GSTile.SLOPE_FLAT) return "H";
    return "F";
}

function OpenTTDBenchBridge::BuildVehicles(unused) {
    local out = "[";
    local first = true;
    local list = GSVehicleList();
    for (local vehicle = list.Begin(); !list.IsEnd(); vehicle = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        local tile = GSVehicle.GetLocation(vehicle);
        out = out + "{\"vehicle_id\":" + vehicle;
        out = out + ",\"name\":\"" + Escape(GSVehicle.GetName(vehicle)) + "\"";
        out = out + ",\"type\":" + GSVehicle.GetVehicleType(vehicle);
        out = out + ",\"engine\":" + GSVehicle.GetEngineType(vehicle);
        out = out + ",\"tile\":[" + GSMap.GetTileX(tile) + "," + GSMap.GetTileY(tile) + "]";
        out = out + ",\"age_days\":" + GSVehicle.GetAge(vehicle);
        out = out + ",\"reliability\":" + GSVehicle.GetReliability(vehicle);
        out = out + ",\"running_cost\":" + GSVehicle.GetRunningCost(vehicle);
        /* Max speed is a property of the engine, not of the built vehicle: there
         * is no GSVehicle.GetMaxSpeed, and asking for one kills the section. */
        out = out + ",\"max_speed\":" +
              GSEngine.GetMaxSpeed(GSVehicle.GetEngineType(vehicle));
        out = out + ",\"current_speed\":" + GSVehicle.GetCurrentSpeed(vehicle);
        out = out + ",\"profit_this_year\":" + GSVehicle.GetProfitThisYear(vehicle);
        out = out + ",\"profit_last_year\":" + GSVehicle.GetProfitLastYear(vehicle);
        out = out + ",\"in_depot\":" + Bool(GSVehicle.IsInDepot(vehicle));
        out = out + ",\"stopped\":" + Bool(GSVehicle.IsStoppedInDepot(vehicle));
        out = out + ",\"state\":" + GSVehicle.GetState(vehicle);
        out = out + ",\"cargo\":" + VehicleCargo(vehicle);
        out = out + ",\"orders\":" + VehicleOrders(vehicle);
        out = out + "}";
    }
    return out + "]";
}

function OpenTTDBenchBridge::VehicleCargo(vehicle) {
    /* Carried amount per cargo label. The agent needs this to tell a loaded
     * vehicle from an empty one, which is most of diagnosing a bad route. */
    local out = "{";
    local first = true;
    local cargoes = GSCargoList();
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        local amount = GSVehicle.GetCargoLoad(vehicle, cargo);
        if (amount <= 0) continue;
        if (!first) out = out + ",";
        first = false;
        out = out + "\"" + Escape(GSCargo.GetCargoLabel(cargo)) + "\":" + amount;
    }
    return out + "}";
}

function OpenTTDBenchBridge::VehicleOrders(vehicle) {
    local out = "[";
    local count = GSOrder.GetOrderCount(vehicle);
    for (local index = 0; index < count; index++) {
        if (index > 0) out = out + ",";
        local destination = GSOrder.GetOrderDestination(vehicle, index);
        out = out + "{\"tile\":[" + GSMap.GetTileX(destination) + "," +
              GSMap.GetTileY(destination) + "]";
        out = out + ",\"station_id\":" + GSStation.GetStationID(destination);
        out = out + ",\"flags\":" + GSOrder.GetOrderFlags(vehicle, index) + "}";
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildStations(unused) {
    local out = "[";
    local first = true;
    local list = GSStationList(GSStation.STATION_ANY);
    for (local station = list.Begin(); !list.IsEnd(); station = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        local tile = GSBaseStation.GetLocation(station);
        out = out + "{\"station_id\":" + station;
        out = out + ",\"name\":\"" + Escape(GSBaseStation.GetName(station)) + "\"";
        out = out + ",\"tile\":[" + GSMap.GetTileX(tile) + "," + GSMap.GetTileY(tile) + "]";
        out = out + ",\"kinds\":" + StationKinds(station);
        out = out + ",\"waiting\":" + StationCargo(station);
        out = out + ",\"ratings\":" + StationRatings(station);
        out = out + "}";
    }
    return out + "]";
}

/* Which kinds of stop this station has. A list rather than a single value
 * because OpenTTD merges adjacent stops into one station: a bus stop and a truck
 * stop side by side share a station_id and both kinds are true of it.
 *
 * Without this the observation says an agent owns a station but not what can call
 * there, so it cannot tell a dock from a bus stop except by remembering what it
 * built -- and after a resume there is nothing to remember. */
function OpenTTDBenchBridge::StationKinds(station) {
    local kinds = [];
    if (GSStation.HasStationType(station, GSStation.STATION_TRAIN)) kinds.append("RAIL");
    if (GSStation.HasStationType(station, GSStation.STATION_BUS_STOP)) kinds.append("BUS");
    if (GSStation.HasStationType(station, GSStation.STATION_TRUCK_STOP)) kinds.append("TRUCK");
    if (GSStation.HasStationType(station, GSStation.STATION_AIRPORT)) kinds.append("AIRPORT");
    if (GSStation.HasStationType(station, GSStation.STATION_DOCK)) kinds.append("DOCK");

    local out = "[";
    foreach (index, kind in kinds) {
        if (index > 0) out = out + ",";
        out = out + "\"" + kind + "\"";
    }
    return out + "]";
}

function OpenTTDBenchBridge::ProbeTile(tile, radius) {
    /* Company mode, like the state extraction: the *List classes are scoped to
     * the current company outside it, and this is the one difference between
     * this query and the state read that has not been ruled out. */
    local mode = GSCompanyMode(company_id);

    local out = "{\"t\":\"probe\",\"tile\":[" + GSMap.GetTileX(tile) + "," +
                GSMap.GetTileY(tile) + "],\"radius\":" + radius +
                ",\"valid_tile\":" + Bool(GSMap.IsValidTile(tile)) + ",\"cargo\":{";
    local first = true;
    local seen = 0;
    local failure = "";
    local cargoes = GSCargoList();
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        seen++;
        local produced = 0;
        local accepted = 0;
        /* Reported rather than thrown: if these are not callable from a
         * GameScript, "every cargo is zero" and "the call does not exist" look
         * identical from outside, and that ambiguity has already cost hours. */
        try {
            produced = GSTile.GetCargoProduction(tile, cargo, 1, 1, radius);
            accepted = GSTile.GetCargoAcceptance(tile, cargo, 1, 1, radius);
        } catch (error) {
            failure = "" + error;
            break;
        }
        if (produced <= 0 && accepted <= 0) continue;
        if (!first) out = out + ",";
        first = false;
        out = out + "\"" + Escape(GSCargo.GetCargoLabel(cargo)) +
              "\":{\"produced\":" + produced + ",\"accepted\":" + accepted + "}";
    }
    out = out + "},\"cargo_types_seen\":" + seen;
    if (failure != "") out = out + ",\"error\":\"" + Escape(failure) + "\"";
    return out + "}";
}

function OpenTTDBenchBridge::StationCargo(station) {
    local out = "{";
    local first = true;
    local cargoes = GSCargoList();
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        local waiting = GSStation.GetCargoWaiting(station, cargo);
        if (waiting <= 0) continue;
        if (!first) out = out + ",";
        first = false;
        out = out + "\"" + Escape(GSCargo.GetCargoLabel(cargo)) + "\":" + waiting;
    }
    return out + "}";
}

function OpenTTDBenchBridge::StationRatings(station) {
    /* Rating drives both revenue and how much cargo a source sends, so omitting it
     * would hide the mechanism that makes neglecting a station costly. */
    local out = "{";
    local first = true;
    local cargoes = GSCargoList();
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        if (!GSStation.HasCargoRating(station, cargo)) continue;
        if (!first) out = out + ",";
        first = false;
        out = out + "\"" + Escape(GSCargo.GetCargoLabel(cargo)) + "\":" +
              GSStation.GetCargoRating(station, cargo);
    }
    return out + "}";
}

function OpenTTDBenchBridge::BuildDepots(unused) {
    local out = "[";
    local first = true;
    local list = GSDepotList(GSTile.TRANSPORT_ROAD);
    for (local depot = list.Begin(); !list.IsEnd(); depot = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        out = out + "{\"depot_id\":" + depot + ",\"tile\":[" + GSMap.GetTileX(depot) +
              "," + GSMap.GetTileY(depot) + "],\"mode\":\"ROAD\"}";
    }
    local rail = GSDepotList(GSTile.TRANSPORT_RAIL);
    for (local depot = rail.Begin(); !rail.IsEnd(); depot = rail.Next()) {
        if (!first) out = out + ",";
        first = false;
        out = out + "{\"depot_id\":" + depot + ",\"tile\":[" + GSMap.GetTileX(depot) +
              "," + GSMap.GetTileY(depot) + "],\"mode\":\"RAIL\"}";
    }
    local water = GSDepotList(GSTile.TRANSPORT_WATER);
    for (local depot = water.Begin(); !water.IsEnd(); depot = water.Next()) {
        if (!first) out = out + ",";
        first = false;
        out = out + "{\"depot_id\":" + depot + ",\"tile\":[" + GSMap.GetTileX(depot) +
              "," + GSMap.GetTileY(depot) + "],\"mode\":\"WATER\"}";
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildTowns(unused) {
    local out = "[";
    local first = true;
    local list = GSTownList();
    for (local town = list.Begin(); !list.IsEnd(); town = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        local tile = GSTown.GetLocation(town);
        out = out + "{\"town_id\":" + town;
        out = out + ",\"name\":\"" + Escape(GSTown.GetName(town)) + "\"";
        out = out + ",\"population\":" + GSTown.GetPopulation(town);
        out = out + ",\"houses\":" + GSTown.GetHouseCount(town);
        out = out + ",\"tile\":[" + GSMap.GetTileX(tile) + "," + GSMap.GetTileY(tile) + "]";
        out = out + ",\"rating\":" + GSTown.GetRating(town, company_id);
        out = out + ",\"produces\":" + TownProduction(town);
        out = out + "}";
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildIndustries(unused) {
    local out = "[";
    local first = true;
    local list = GSIndustryList();
    for (local industry = list.Begin(); !list.IsEnd(); industry = list.Next()) {
        if (!first) out = out + ",";
        first = false;
        local tile = GSIndustry.GetLocation(industry);
        out = out + "{\"industry_id\":" + industry;
        out = out + ",\"type\":" + GSIndustry.GetIndustryType(industry);
        out = out + ",\"name\":\"" + Escape(GSIndustry.GetName(industry)) + "\"";
        out = out + ",\"tile\":[" + GSMap.GetTileX(tile) + "," + GSMap.GetTileY(tile) + "]";
        out = out + ",\"produces\":" + IndustryProduction(industry);
        out = out + ",\"accepts\":" + IndustryAcceptance(industry);
        out = out + "}";
    }
    return out + "]";
}

/* What a town puts out, in the same shape as an industry's production.
 *
 * Towns are where passengers and mail come from, and without this the benchmark
 * counted only industry cargo: a model that ran a bus network was scored as
 * having moved nothing at all. One did, for a whole episode.
 *
 * OpenTTD reports the transported share as a percentage rather than a count, so
 * the count is reconstructed from it. */
function OpenTTDBenchBridge::TownProduction(town) {
    local out = "{";
    local first = true;
    local cargoes = GSCargoList();
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        local produced = GSTown.GetLastMonthProduction(town, cargo);
        if (produced <= 0) continue;
        local supplied = GSTown.GetLastMonthSupplied(town, cargo);
        local percentage = GSTown.GetLastMonthTransportedPercentage(town, cargo);
        if (percentage < 0) percentage = 0;
        if (!first) out = out + ",";
        first = false;
        out = out + "\"" + Escape(GSCargo.GetCargoLabel(cargo)) + "\":{" +
              "\"last_month\":" + produced +
              ",\"supplied\":" + supplied +
              ",\"transported\":" + ((supplied * percentage) / 100) + "}";
    }
    return out + "}";
}

function OpenTTDBenchBridge::IndustryProduction(industry) {
    local out = "{";
    local first = true;
    local cargoes = GSCargoList_IndustryProducing(industry);
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        if (!first) out = out + ",";
        first = false;
        out = out + "\"" + Escape(GSCargo.GetCargoLabel(cargo)) + "\":{" +
              "\"waiting\":" + GSIndustry.GetStockpiledCargo(industry, cargo) +
              ",\"last_month\":" + GSIndustry.GetLastMonthProduction(industry, cargo) +
              ",\"transported\":" + GSIndustry.GetLastMonthTransported(industry, cargo) + "}";
    }
    return out + "}";
}

function OpenTTDBenchBridge::IndustryAcceptance(industry) {
    local out = "[";
    local first = true;
    local cargoes = GSCargoList_IndustryAccepting(industry);
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        if (!first) out = out + ",";
        first = false;
        out = out + "\"" + Escape(GSCargo.GetCargoLabel(cargo)) + "\"";
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildEngines(unused) {
    /* Only buyable engines: availability is a function of the in-game year, and an
     * agent told about an engine it cannot buy would waste turns discovering that. */
    local pieces = [];
    foreach (entry in [
        [GSVehicle.VT_ROAD, "ROAD"],
        [GSVehicle.VT_RAIL, "RAIL"],
        [GSVehicle.VT_WATER, "WATER"],
        [GSVehicle.VT_AIR, "AIR"]
    ]) {
        local list = GSEngineList(entry[0]);
        for (local engine = list.Begin(); !list.IsEnd(); engine = list.Next()) {
            if (!GSEngine.IsBuildable(engine)) continue;
            pieces.push(EngineJson(engine, entry[1]));
        }
    }
    return JoinArray(pieces);
}

function OpenTTDBenchBridge::EngineJson(engine, mode) {
    local out = "{\"engine_id\":" + engine;
    out = out + ",\"name\":\"" + Escape(GSEngine.GetName(engine)) + "\"";
    out = out + ",\"mode\":\"" + mode + "\"";
    out = out + ",\"cargo\":\"" +
          Escape(GSCargo.GetCargoLabel(GSEngine.GetCargoType(engine))) + "\"";
    out = out + ",\"capacity\":" + GSEngine.GetCapacity(engine);
    out = out + ",\"max_speed\":" + GSEngine.GetMaxSpeed(engine);
    out = out + ",\"cost\":" + GSEngine.GetPrice(engine);
    out = out + ",\"running_cost\":" + GSEngine.GetRunningCost(engine);
    out = out + ",\"reliability\":" + GSEngine.GetReliability(engine);
    /* OpenTTD's own notion of how modern an engine is, so nothing here has to
     * invent one from catalogue order. */
    out = out + ",\"design_year\":" + GSDate.GetYear(GSEngine.GetDesignDate(engine));
    return out + "}";
}

function OpenTTDBenchBridge::JoinArray(pieces) {
    /* Squirrel has no join, and hand-rolled comma bookkeeping inside four nested
     * loops is where malformed JSON comes from. Collect, then join once. */
    local out = "[";
    for (local index = 0; index < pieces.len(); index++) {
        if (index > 0) out = out + ",";
        out = out + pieces[index];
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildCompetitors(unused) {
    /* Public figures only: an agent must not see a rival's internals, because a
     * human player cannot. */
    local out = "[";
    local first = true;
    for (local other = 0; other < 15; other++) {
        local resolved = GSCompany.ResolveCompanyID(other);
        if (resolved == GSCompany.COMPANY_INVALID) continue;
        if (other == company_id) continue;
        if (!first) out = out + ",";
        first = false;
        out = out + "{\"company_id\":" + other;
        out = out + ",\"name\":\"" + Escape(GSCompany.GetName(resolved)) + "\"";
        out = out + ",\"value\":" +
              GSCompany.GetQuarterlyCompanyValue(resolved, GSCompany.CURRENT_QUARTER);
        out = out + "}";
    }
    return out + "]";
}

function OpenTTDBenchBridge::BuildCargoTypes(unused) {
    /* The cargo vocabulary of *this* game, so the harness maps labels to benchmark
     * names from data rather than from an assumption about the base set. */
    local out = "[";
    local first = true;
    local cargoes = GSCargoList();
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        if (!first) out = out + ",";
        first = false;
        out = out + "{\"cargo_id\":" + cargo;
        out = out + ",\"label\":\"" + Escape(GSCargo.GetCargoLabel(cargo)) + "\"";
        out = out + ",\"freight\":" + Bool(GSCargo.IsFreight(cargo));
        out = out + "}";
    }
    return out + "]";
}

/* ------------------------------------------------------------------ */
/* Action execution                                                   */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::ExecuteBatch(batch) {
    /* GSCompanyMode makes every construction call below act as the benchmark's
     * company rather than as the (company-less) game script. */
    local mode = GSCompanyMode(company_id);
    SelectInfrastructureTypes();
    local out = "{\"t\":\"results\",\"results\":[";

    for (local index = 0; index < batch.len(); index++) {
        if (index > 0) out = out + ",";
        local action = batch[index];
        local verb = ("action" in action) ? action.action : "";
        local ok = false;
        local message = "";
        local created = "null";

        try {
            local result = Perform(verb, action);
            ok = result.ok;
            message = result.message;
            created = result.created;
        } catch (exception) {
            /* An exception here is a bug in the bridge, not a rejected action, and
             * saying so is more useful than reporting a game refusal that did not
             * happen. */
            ok = false;
            message = "bridge error: " + exception;
        }

        if (!ok && message == "") message = ErrorText();
        out = out + "{\"index\":" + index + ",\"ok\":" + Bool(ok) +
              ",\"error\":\"" + Escape(message) + "\",\"created\":" + created + "}";
    }

    mode = null;  /* Leave company mode. */
    return out + "]}";
}

function OpenTTDBenchBridge::SelectInfrastructureTypes() {
    /* Road and rail construction operate on a *currently selected* type, and the
     * default selection is none -- so every road and rail call fails with
     * ERR_PRECONDITION_FAILED until something chooses one. Nothing in the error
     * says so, which makes this the single most expensive thing to rediscover.
     *
     * The first available type is chosen deterministically: in 1950 temperate that
     * is plain road and conventional rail, and picking by list order keeps the
     * choice reproducible rather than dependent on iteration mood. */
    if (GSRoad.IsRoadTypeAvailable(GSRoad.ROADTYPE_ROAD)) {
        GSRoad.SetCurrentRoadType(GSRoad.ROADTYPE_ROAD);
    }
    local rail_types = GSRailTypeList();
    for (local rail = rail_types.Begin(); !rail_types.IsEnd(); rail = rail_types.Next()) {
        if (GSRail.IsRailTypeAvailable(rail)) {
            GSRail.SetCurrentRailType(rail);
            break;
        }
    }
}

function OpenTTDBenchBridge::Result(ok, message, created) {
    return { ok = ok, message = message, created = created };
}

function OpenTTDBenchBridge::Perform(verb, action) {
    switch (verb) {
        case "SkipTurn":
            return Result(true, "", "null");

        /* -- track and road ------------------------------------------- */
        case "BuildRail": {
            local from_tile = TileOf(action.from);
            local to_tile = TileOf(action.to);
            local through = MidpointTile(action.from, action.to);
            return Result(GSRail.BuildRail(from_tile, through, to_tile), "", "null");
        }
        case "BuildRoad":
            return Result(GSRoad.BuildRoad(TileOf(action.from), TileOf(action.to)), "", "null");
        case "ConnectRoad":
            return ConnectRoad(action);

        /* -- stations -------------------------------------------------- */
        case "BuildStation":
            return BuildStationOfKind(("kind" in action) ? action.kind : "TRUCK", action);
        case "BuildAirport":
            return BuildStationOfKind("AIRPORT", action);
        case "BuildDock":
            return BuildStationOfKind("DOCK", action);

        /* -- depots ---------------------------------------------------- */
        case "BuildDepot":
            return BuildDepotOfMode(DepotMode(action), action);

        /* -- structures ------------------------------------------------ */
        case "BuildBridge": {
            local from_tile = TileOf(action.from);
            local to_tile = TileOf(action.to);
            local vehicle_type = ModeVehicleType(("mode" in action) ? action.mode : "ROAD");
            local bridges = GSBridgeList_Length(
                GSMap.DistanceManhattan(from_tile, to_tile) + 1);
            if (bridges.Count() == 0) {
                return Result(false, "no bridge type spans that distance yet", "null");
            }
            return Result(
                GSBridge.BuildBridge(vehicle_type, bridges.Begin(), from_tile, to_tile),
                "", "null");
        }
        case "BuildTunnel": {
            local vehicle_type = ModeVehicleType(("mode" in action) ? action.mode : "ROAD");
            return Result(GSTunnel.BuildTunnel(vehicle_type, TileOf(action.from)), "", "null");
        }
        case "BuildSignal": {
            local tile = TileOf(action.tile);
            /* A signal needs the tile it faces; use the next tile along the track. */
            local front = ("towards" in action) ? TileOf(action.towards) : tile + 1;
            return Result(
                GSRail.BuildSignal(tile, front, SignalType(action)), "", "null");
        }
        case "Terraform": {
            local tile = TileOf(action.tile);
            local direction = ("direction" in action) ? action.direction : "UP";
            local slope = GSTile.SLOPE_ELEVATED;
            if (direction == "DOWN") {
                return Result(GSTile.LowerTile(tile, slope), "", "null");
            }
            return Result(GSTile.RaiseTile(tile, slope), "", "null");
        }
        case "Demolish":
            return Demolish(action);

        /* -- fleet ----------------------------------------------------- */
        case "PurchaseVehicle":
            return PurchaseVehicle(action);
        case "SellVehicle":
            return Result(GSVehicle.SellVehicle(action.vehicle_id), "", "null");
        case "ModifyOrders":
            return ModifyOrders(action);
        case "SendVehicleToDepot":
            return Result(GSVehicle.SendVehicleToDepot(action.vehicle_id), "", "null");
        case "StartStopVehicle":
            return StartStopVehicle(action);

        /* -- admin and finance ----------------------------------------- */
        case "RenameStation":
            return Result(GSBaseStation.SetName(action.station_id, action.name), "", "null");
        case "TakeLoan":
            return Result(
                GSCompany.SetLoanAmount(GSCompany.GetLoanAmount() + action.amount),
                "", "null");
        case "RepayLoan": {
            local target = GSCompany.GetLoanAmount() - action.amount;
            if (target < 0) target = 0;
            return Result(GSCompany.SetLoanAmount(target), "", "null");
        }
    }
    return Result(false, "the bridge does not implement action '" + verb + "'", "null");
}

/* Connect two tiles by road, routing around whatever is in the way.
 *
 * The agent says what it wants joined; OpenTTD's pathfinder works out how. That
 * is the division of labour a strategy benchmark wants -- deciding *which*
 * industries to link and whether the money is there is the interesting judgement,
 * while tile-by-tile obstacle avoidance is a solved problem the game already
 * ships a solution for.
 *
 * The path can include bridges and tunnels: consecutive path nodes more than one
 * tile apart mean the pathfinder chose to span the gap, and the correct response
 * is to build the structure rather than a road tile.
 *
 * Reports what it built and what it cost, or why it could not -- never a bare
 * false, because "no route exists" and "you cannot afford it" call for different
 * decisions next turn. */
function OpenTTDBenchBridge::ConnectRoad(action) {
    local from_end = TileOf(TileField(action));
    local to_end = TileOf(action.to);
    if (from_end == to_end) {
        return Result(false, "from and to are the same tile", "null");
    }

    /* Route between the tiles vehicles drive on, not the buildings themselves --
     * see RoadAccessTile. Connecting two truck stops is the ordinary case, and
     * before this the pathfinder reported "no route exists" for every one of them. */
    local from = RoadAccessTile(from_end);
    local to = RoadAccessTile(to_end);

    if (from == to) {
        local shared = JoinToRoad(from_end, from) + JoinToRoad(to_end, to);
        if (shared != "") return Result(false, shared, "null");
        return Result(true, "", "{\"road_tiles\":0,\"bridges\":0,\"tunnels\":0,\"cost\":0}");
    }

    local finder = RoadPathFinder();
    finder.InitializePath([from], [to]);

    /* FindPath(n) runs n iterations and returns `false` for "not finished yet",
     * `null` for "no route exists", or the path. It is meant to be called in a
     * loop so a script can yield between slices -- calling it once and treating
     * `false` as failure rejects every route that needs more than one slice,
     * which was most of them: a 24-tile haul reported "ran out of search steps"
     * with 8000 iterations allowed in a single call. */
    local path = false;
    local slices = 0;
    while (path == false && slices < PATHFINDER_SLICES) {
        path = finder.FindPath(PATHFINDER_STEPS_PER_SLICE);
        slices++;
    }
    if (path == false) {
        return Result(false,
                      "no route found after " + (slices * PATHFINDER_STEPS_PER_SLICE) +
                      " search steps; the two places may be too far apart or " +
                      "separated by ground the pathfinder will not cross",
                      "null");
    }
    if (path == null) {
        return Result(false,
                      "no road route exists between those tiles; they may be " +
                      "separated by water, or an endpoint may be occupied -- a road " +
                      "must start and end on buildable ground",
                      "null");
    }

    local before = GSCompany.GetBankBalance(GSCompany.COMPANY_SELF);
    local built = 0;
    local bridges = 0;
    local tunnels = 0;
    local failure = "";

    /* `parent` is a Squirrel keyword -- the class metamember -- so a local of
     * that name is a syntax error, and a syntax error here kills the whole
     * GameScript before it announces itself. That reads to the harness as a
     * bridge that never came up. */
    while (path != null) {
        local ancestor = path.GetParent();
        if (ancestor != null) {
            local node = path.GetTile();
            local previous = ancestor.GetTile();
            if (GSMap.DistanceManhattan(node, previous) == 1) {
                if (!GSRoad.BuildRoad(previous, node) && !GSRoad.AreRoadTilesConnected(previous, node)) {
                    failure = "road refused at " + TileText(previous) + "-" +
                              TileText(node) + ": " + ErrorText();
                    break;
                }
                built++;
            } else {
                /* A gap means the pathfinder chose to span it. Try a tunnel first;
                 * if the ground does not allow one, bridge it. */
                if (GSTunnel.GetOtherTunnelEnd(previous) == node) {
                    if (!GSTunnel.BuildTunnel(GSVehicle.VT_ROAD, previous)) {
                        failure = "tunnel refused at " + TileText(previous) + ": " +
                                  ErrorText();
                        break;
                    }
                    tunnels++;
                } else {
                    local length = GSMap.DistanceManhattan(previous, node) + 1;
                    local types = GSBridgeList_Length(length);
                    if (types.IsEmpty()) {
                        failure = "no bridge long enough for " + length + " tiles at " +
                                  TileText(previous);
                        break;
                    }
                    if (!GSBridge.BuildBridge(GSVehicle.VT_ROAD, types.Begin(), previous, node)) {
                        failure = "bridge refused at " + TileText(previous) + ": " +
                                  ErrorText();
                        break;
                    }
                    bridges++;
                }
            }
        }
        path = ancestor;
    }

    if (failure == "") {
        failure = JoinToRoad(from_end, from) + JoinToRoad(to_end, to);
    }

    local spent = before - GSCompany.GetBankBalance(GSCompany.COMPANY_SELF);
    local created = "{\"road_tiles\":" + built + ",\"bridges\":" + bridges +
                    ",\"tunnels\":" + tunnels + ",\"cost\":" + spent + "}";
    if (failure != "") {
        /* Partial routes are reported as failures: a road that stops short
         * connects nothing, and calling it success would have the agent buy
         * vehicles for a route that does not exist. */
        return Result(false,
                      "route partly built (" + built + " tiles) then " + failure,
                      created);
    }
    return Result(true, "", created);
}

/* The tile a vehicle uses to reach whatever is on this one.
 *
 * A bay truck stop and a road depot are buildings, not road you can lay across:
 * asked whether it can build road from a truck stop to each of its four
 * neighbours, the pathfinder is told no four times and concludes no route exists.
 * Vehicles enter these tiles from one particular side, and that side is where a
 * road actually has to arrive. Drive-through stops are ordinary road and pass
 * through unchanged. */
function OpenTTDBenchBridge::RoadAccessTile(tile) {
    if (GSRoad.IsRoadDepotTile(tile)) return GSRoad.GetRoadDepotFrontTile(tile);
    if (GSRoad.IsRoadStationTile(tile) && !GSRoad.IsDriveThroughRoadStationTile(tile)) {
        return GSRoad.GetRoadStationFrontTile(tile);
    }
    return tile;
}

/* Join a stop or depot to the road that now reaches its front tile. Road arriving
 * beside a truck stop is not the same as road leading into it, and a stop nothing
 * can drive into collects nothing for ever -- silently. */
function OpenTTDBenchBridge::JoinToRoad(building, access) {
    if (building == access) return "";
    if (GSRoad.AreRoadTilesConnected(access, building)) return "";
    GSRoad.BuildRoad(access, building);
    if (GSRoad.AreRoadTilesConnected(access, building)) return "";
    return "the road reached " + TileText(access) + " but nothing could drive from " +
           "there into " + TileText(building) + ": " + ErrorText();
}

/* Clear every tile in the rectangle the action asks for.
 *
 * This used to call DemolishTile on the `from` tile and return its result,
 * ignoring `to` entirely -- so an agent asking to clear a 5x5 area had one tile
 * cleared and was told it worked. A silent partial success is the one thing this
 * bridge is not allowed to do: everything else reports what it could not do.
 *
 * Bounded, because a careless rectangle over a large map is tens of thousands of
 * operations. Over the bound it refuses and says so, rather than clearing part of
 * the area and reporting success -- the very bug this replaces. */
function OpenTTDBenchBridge::Demolish(action) {
    local a = TileOf(TileField(action));
    local b = ("to" in action) ? TileOf(action.to) : a;
    local x0 = GSMap.GetTileX(a); local y0 = GSMap.GetTileY(a);
    local x1 = GSMap.GetTileX(b); local y1 = GSMap.GetTileY(b);
    if (x1 < x0) { local t = x0; x0 = x1; x1 = t; }
    if (y1 < y0) { local t = y0; y0 = y1; y1 = t; }

    local area = (x1 - x0 + 1) * (y1 - y0 + 1);
    if (area > MAX_DEMOLISH_TILES) {
        return Result(false, "area of " + area + " tiles exceeds the limit of " +
                             MAX_DEMOLISH_TILES + "; demolish it in smaller pieces",
                      "null");
    }

    local cleared = 0;
    local failed = 0;
    for (local y = y0; y <= y1; y++) {
        for (local x = x0; x <= x1; x++) {
            if (GSTile.DemolishTile(GSMap.GetTileIndex(x, y))) cleared++;
            else failed++;
        }
    }
    if (cleared == 0) {
        return Result(false, "nothing in the area could be cleared", "null");
    }
    /* Partial success is reported as success with a count, because the tiles that
     * did clear are genuinely cleared and the agent needs to know how many. */
    return Result(true, (failed > 0)
                            ? ("cleared " + cleared + " tile(s); " + failed + " could not be")
                            : "",
                  "{\"tiles_cleared\":" + cleared + "}");
}

function OpenTTDBenchBridge::TileField(action) {
    /* Actions name their tile differently depending on shape; accept either rather
     * than rejecting a well-formed action over a field name. */
    if ("tile" in action) return action.tile;
    if ("from" in action) return action.from;
    return [0, 0];
}

function OpenTTDBenchBridge::BuildStationOfKind(kind, action) {
    local tile = TileOf(TileField(action));
    if (kind == "TRUCK" || kind == "BUS") {
        local stop_type = (kind == "BUS") ? GSRoad.ROADVEHTYPE_BUS : GSRoad.ROADVEHTYPE_TRUCK;
        local front = ("towards" in action)
            ? TileOf(action.towards)
            : RoadFacingTile(tile);
        if (front == null) return Result(false, RoadFacingFailure(tile), "null");
        local ok = GSRoad.BuildRoadStation(tile, front, stop_type, GSStation.STATION_NEW);
        return Result(ok, "", CreatedStation(tile, ok));
    }
    if (kind == "RAIL") {
        local ok = GSRail.BuildRailStation(
            tile, GSRail.RAILTRACK_NE_SW,
            ("platforms" in action) ? action.platforms : 1,
            ("length" in action) ? action.length : 2,
            GSStation.STATION_NEW);
        return Result(ok, "", CreatedStation(tile, ok));
    }
    if (kind == "AIRPORT") {
        local size = ("size" in action) ? action.size : "SMALL";
        local type = GSAirport.AT_SMALL;
        if (size == "LARGE") type = GSAirport.AT_LARGE;
        else if (size == "INTERNATIONAL") type = GSAirport.AT_INTERNATIONAL;
        else if (size != "SMALL") return Result(false, "unknown airport size '" + size + "'", "null");
        if (!GSAirport.IsAirportInformationAvailable(type) || !GSAirport.IsValidAirportType(type)) {
            return Result(false, "the " + size + " airport is not available in this year", "null");
        }
        local ok = GSAirport.BuildAirport(tile, type, GSStation.STATION_NEW);
        return Result(ok, "", CreatedStation(tile, ok));
    }
    if (kind == "DOCK") {
        local ok = GSMarine.BuildDock(tile, GSStation.STATION_NEW);
        return Result(ok, "", CreatedStation(tile, ok));
    }
    return Result(false, "unknown station kind '" + kind + "'", "null");
}

function OpenTTDBenchBridge::SignalType(action) {
    local name = ("type" in action) ? action.type : "BLOCK";
    if (name == "ENTRY") return GSRail.SIGNALTYPE_ENTRY;
    if (name == "EXIT") return GSRail.SIGNALTYPE_EXIT;
    if (name == "COMBO") return GSRail.SIGNALTYPE_COMBO;
    if (name == "PATH") return GSRail.SIGNALTYPE_PBS;
    if (name == "PATH_ONEWAY") return GSRail.SIGNALTYPE_PBS_ONEWAY;
    return GSRail.SIGNALTYPE_NORMAL;
}

/* StartStopVehicle names the state it wants, so honour it rather than toggling.
 * Toggling turned "make sure this is running" into "stop it" whenever the vehicle
 * was already running -- the opposite of what was asked, reported as success. */
function OpenTTDBenchBridge::StartStopVehicle(action) {
    local vehicle = action.vehicle_id;
    if (!GSVehicle.IsValidVehicle(vehicle)) {
        return Result(false, "vehicle " + vehicle + " does not exist", "null");
    }
    if ("running" in action) {
        local stopped = (GSVehicle.GetState(vehicle) == GSVehicle.VS_STOPPED);
        local wanted_running = (action.running != 0);
        if (wanted_running != stopped) {
            return Result(true, "already " + (wanted_running ? "running" : "stopped"), "null");
        }
    }
    return Result(GSVehicle.StartStopVehicle(vehicle), "", "null");
}

function OpenTTDBenchBridge::CreatedStation(tile, ok) {
    if (!ok) return "null";
    return "{\"station_id\":" + GSStation.GetStationID(tile) + "}";
}

/* BuildDepot names a vehicle kind, not a transport mode -- that is what the
 * action schema asks for and what the agent is told to send. The bridge read
 * `mode` and fell back to ROAD, so asking for a TRAIN depot built a road one and
 * reported success. */
function OpenTTDBenchBridge::DepotMode(action) {
    if ("mode" in action) return action.mode;
    if ("kind" in action) {
        local kind = action.kind;
        if (kind == "TRAIN") return "RAIL";
        if (kind == "SHIP") return "WATER";
        if (kind == "AIRCRAFT") return "AIR";
        return "ROAD";
    }
    return "ROAD";
}

function OpenTTDBenchBridge::BuildDepotOfMode(mode, action) {
    local tile = TileOf(TileField(action));
    local front = ("towards" in action) ? TileOf(action.towards) : null;
    if (front == null) {
        front = (mode == "ROAD") ? RoadFacingTile(tile) : NeighbourTile(tile);
    }
    if (front == null) return Result(false, RoadFacingFailure(tile), "null");
    local ok = false;
    if (mode == "ROAD") ok = GSRoad.BuildRoadDepot(tile, front);
    else if (mode == "RAIL") ok = GSRail.BuildRailDepot(tile, front);
    else if (mode == "WATER") ok = GSMarine.BuildWaterDepot(tile, front);
    else return Result(false, "unknown depot mode '" + mode + "'", "null");

    /* OpenTTD addresses a depot by its tile and issues no separate identifier, so
     * that is what depot_id means here and in the observation. Returning it makes
     * a depot usable the moment it is built: without it the only way to buy a
     * vehicle at a depot just built was to guess its id from the next observation. */
    return Result(ok, "", ok ? ("{\"depot_id\":" + tile + "}") : "null");
}

function OpenTTDBenchBridge::PurchaseVehicle(action) {
    local depot = TileOf(TileField(action));
    local engine = action.engine_id;

    local wanted = ("count" in action) ? action.count : 1;
    if (wanted < 1) wanted = 1;
    if (wanted > 20) wanted = 20;

    local cargo = -1;
    if ("cargo" in action) {
        cargo = CargoByLabel(action.cargo);
        if (cargo < 0) return Result(false, "no cargo called '" + action.cargo + "'", "null");
        if (!GSEngine.CanRefitCargo(engine, cargo)) {
            return Result(false, GSEngine.GetName(engine) + " cannot be refitted to " +
                          action.cargo + "; choose an engine whose own cargo is " +
                          action.cargo, "null");
        }
    }

    local built = [];
    local refused = "";
    for (local index = 0; index < wanted; index++) {
        local vehicle = (cargo < 0)
            ? GSVehicle.BuildVehicle(depot, engine)
            : GSVehicle.BuildVehicleWithRefit(depot, engine, cargo);
        if (!GSVehicle.IsValidVehicle(vehicle)) {
            refused = ErrorText();
            break;
        }
        if ("name" in action && wanted == 1) GSVehicle.SetName(vehicle, action.name);
        local orders = ApplyOrders(vehicle, action);
        if (orders != "") {
            GSVehicle.SellVehicle(vehicle);
            return Result(false, orders, "null");
        }
        /* Started explicitly: a vehicle bought and left in the depot earns nothing, and
         * silently leaving it stopped would look like a working purchase. */
        GSVehicle.StartStopVehicle(vehicle);
        built.push(vehicle);
    }

    if (built.len() == 0) return Result(false, refused, "null");

    local ids = "[";
    foreach (position, vehicle in built) {
        if (position > 0) ids = ids + ",";
        ids = ids + vehicle;
    }
    ids = ids + "]";

    /* A short delivery is said out loud. Returning three vehicles when eight were
     * asked for, with no comment, is the shape of bug that has already been read as
     * a working purchase more than once. */
    local message = (built.len() < wanted)
        ? ("bought " + built.len() + " of " + wanted + " -- " +
           (refused != "" ? refused : "the game refused the rest"))
        : "";
    return Result(true, message,
                  "{\"vehicle_id\":" + built[0] + ",\"vehicle_ids\":" + ids +
                  ",\"count\":" + built.len() + "}");
}

function OpenTTDBenchBridge::ModifyOrders(action) {
    local vehicle = action.vehicle_id;
    if (!GSVehicle.IsValidVehicle(vehicle)) {
        return Result(false, "vehicle " + vehicle + " does not exist", "null");
    }
    /* Replace wholesale, matching the action's documented meaning. Removing from
     * the end avoids re-indexing the orders still to be removed. */
    local count = GSOrder.GetOrderCount(vehicle);
    for (local index = count - 1; index >= 0; index--) {
        GSOrder.RemoveOrder(vehicle, index);
    }
    local orders = ApplyOrders(vehicle, action);
    if (orders != "") return Result(false, orders, "null");
    return Result(true, "", "null");
}

/* Give a vehicle its schedule. Returns "" when every order took, or a description
 * of the first that did not: a vehicle carrying half a schedule drives a route
 * nobody asked for, and it should not be left running as though it were correct. */
function OpenTTDBenchBridge::ApplyOrders(vehicle, action) {
    if (!("orders" in action)) return "";
    foreach (position, order in action.orders) {
        local station = ("station_id" in order) ? order.station_id : -1;
        if (station < 0) continue;
        if (!GSStation.IsValidStation(station)) {
            return "order " + position + ": station " + station + " does not exist";
        }
        local tile = GSBaseStation.GetLocation(station);
        local flags = ("flags" in order) ? order.flags : GSOrder.OF_NONE;
        if (!GSOrder.AppendOrder(vehicle, tile, flags)) {
            /* Retried without the flags so the difference between "this stop is
             * unreachable" and "that combination of loading flags is not allowed
             * here" shows up in the message rather than as one opaque refusal. */
            local plain = GSOrder.AppendOrder(vehicle, tile, GSOrder.OF_NONE);
            if (plain) {
                GSOrder.RemoveOrder(vehicle, GSOrder.GetOrderCount(vehicle) - 1);
                return "order " + position + " at " + GSBaseStation.GetName(station) +
                       ": those loading flags are not allowed there";
            }
            return "order " + position + " at " + GSBaseStation.GetName(station) +
                   ": " + ErrorText();
        }
    }
    return "";
}

/* OpenTTD's cargo ids are per-game, so a label such as "COAL" has to be looked up
 * rather than hardcoded. */
function OpenTTDBenchBridge::CargoByLabel(label) {
    local cargoes = GSCargoList();
    for (local cargo = cargoes.Begin(); !cargoes.IsEnd(); cargo = cargoes.Next()) {
        if (GSCargo.GetCargoLabel(cargo) == label) return cargo;
    }
    return -1;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                            */
/* ------------------------------------------------------------------ */

function OpenTTDBenchBridge::TileOf(pair) {
    return GSMap.GetTileIndex(pair[0], pair[1]);
}

/* A tile as the agent names it, so a failure message points at a coordinate the
 * agent can act on rather than at OpenTTD's internal tile index. */
function OpenTTDBenchBridge::TileText(tile) {
    return "[" + GSMap.GetTileX(tile) + "," + GSMap.GetTileY(tile) + "]";
}

function OpenTTDBenchBridge::MidpointTile(from_pair, to_pair) {
    return GSMap.GetTileIndex(
        (from_pair[0] + to_pair[0]) / 2,
        (from_pair[1] + to_pair[1]) / 2);
}

/* The side a road stop or road depot should face: one that road can actually be
 * laid from, into this tile. Returns null when no side can.
 *
 * A stop or depot is only usable from the side it faces, and a slope between the
 * two tiles can make that road impossible while the building itself still goes
 * up. That leaves a depot with no way out -- built, paid for, and reported as a
 * success. It cost a model six trucks and an entire episode: it bought them,
 * they sat in the depot, and by the time it worked out why there were two turns
 * left. Testing the road first turns that into an honest refusal.
 *
 * The test runs before the building exists, so it asks whether road can run
 * between the two tiles, which is the same slope constraint the connection
 * later has to satisfy. */
function OpenTTDBenchBridge::RoadFacingTile(tile) {
    local test = GSTestMode();
    local usable = null;
    foreach (candidate in FourNeighbours(tile)) {
        if (!GSMap.IsValidTile(candidate)) continue;
        if (!GSRoad.BuildRoad(candidate, tile)) continue;
        /* An existing road wins: the stop is then already on the network. */
        if (GSRoad.IsRoadTile(candidate)) { test = null; return candidate; }
        if (usable == null) usable = candidate;
    }
    test = null;
    return usable;
}

/* Why no side of this tile can take a road, in the game's own words.
 *
 * Written out per neighbour rather than summarised, because the first version
 * asserted "the ground slopes the wrong way on all four" and the usual cause is
 * nothing of the kind: in a town the neighbours are houses. An agent told the
 * wrong reason moves one tile and fails again, which is exactly what one did,
 * six turns running. */
function OpenTTDBenchBridge::RoadFacingFailure(tile) {
    local test = GSTestMode();
    local parts = [];
    foreach (candidate in FourNeighbours(tile)) {
        if (!GSMap.IsValidTile(candidate)) {
            parts.push(TileText(candidate) + " is off the map");
            continue;
        }
        GSRoad.BuildRoad(candidate, tile);
        parts.push(TileText(candidate) + ": " + ErrorText());
    }
    test = null;

    local out = "nothing could drive into " + TileText(tile) + ", because no " +
                "neighbouring tile can take a road leading into it -- ";
    foreach (index, part in parts) {
        if (index > 0) out = out + "; ";
        out = out + part;
    }
    return out + ". Choose a tile with a clear, level neighbour.";
}

function OpenTTDBenchBridge::FourNeighbours(tile) {
    local x = GSMap.GetTileX(tile);
    local y = GSMap.GetTileY(tile);
    return [
        GSMap.GetTileIndex(x + 1, y),
        GSMap.GetTileIndex(x - 1, y),
        GSMap.GetTileIndex(x, y + 1),
        GSMap.GetTileIndex(x, y - 1)
    ];
}

function OpenTTDBenchBridge::NeighbourTile(tile) {
    /* Road stops and depots need the tile they face. Prefer an existing road, then
     * any buildable neighbour, so the common case works without the agent having
     * to specify an orientation it cannot see. */
    local x = GSMap.GetTileX(tile);
    local y = GSMap.GetTileY(tile);
    local candidates = [
        GSMap.GetTileIndex(x + 1, y),
        GSMap.GetTileIndex(x - 1, y),
        GSMap.GetTileIndex(x, y + 1),
        GSMap.GetTileIndex(x, y - 1)
    ];
    foreach (candidate in candidates) {
        if (GSMap.IsValidTile(candidate) &&
            GSRoad.IsRoadTile(candidate)) return candidate;
    }
    foreach (candidate in candidates) {
        if (GSMap.IsValidTile(candidate) && GSTile.IsBuildable(candidate)) return candidate;
    }
    return candidates[0];
}

function OpenTTDBenchBridge::ModeVehicleType(mode) {
    if (mode == "RAIL") return GSVehicle.VT_RAIL;
    if (mode == "WATER") return GSVehicle.VT_WATER;
    if (mode == "AIR") return GSVehicle.VT_AIR;
    return GSVehicle.VT_ROAD;
}

function OpenTTDBenchBridge::ErrorText() {
    local error = GSError.GetLastError();
    if (error == GSError.ERR_NONE) return "";
    return GSError.GetLastErrorString();
}

function OpenTTDBenchBridge::Bool(value) {
    return value ? "true" : "false";
}

function OpenTTDBenchBridge::Pad2(value) {
    return (value < 10) ? ("0" + value) : ("" + value);
}

function OpenTTDBenchBridge::StringArray(items) {
    local out = "[";
    for (local index = 0; index < items.len(); index++) {
        if (index > 0) out = out + ",";
        out = out + "\"" + Escape(items[index]) + "\"";
    }
    return out + "]";
}

function OpenTTDBenchBridge::Escape(text) {
    if (text == null) return "";
    local out = "";
    foreach (character in "" + text) {
        if (character == '"') out = out + "\\\"";
        else if (character == '\\') out = out + "\\\\";
        else if (character == '\n') out = out + " ";
        else if (character < 32) out = out + " ";
        else out = out + character.tochar();
    }
    return out;
}

function OpenTTDBenchBridge::ParseCommand(text) {
    /* A deliberately minimal reader for the small command grammar above, since
     * Squirrel has no JSON library. It recognises the verb and the numeric and
     * array fields the bridge actually uses; anything else is reported back as an
     * error rather than guessed at. */
    local command = {};
    command.cmd <- ExtractString(text, "cmd");
    /* Numeric fields are read from a fixed list. A command whose key is not here
     * arrives without it, and the handler then dies on a missing index -- which
     * kills the whole GameScript, ends the episode, and looks from the harness
     * like a bridge that stopped answering. Adding a command means adding its
     * keys here. */
    foreach (key in ["days", "y0", "rows", "x", "y", "radius"]) {
        local value = ExtractNumber(text, key);
        if (value != null) command[key] <- value;
    }
    if (text.find("\"batch\"") != null) command.batch <- ParseBatch(text);
    return command;
}

function OpenTTDBenchBridge::ExtractString(text, key) {
    local needle = "\"" + key + "\"";
    local at = text.find(needle);
    if (at == null) return "";
    local colon = text.find(":", at + needle.len());
    if (colon == null) return "";
    local open = text.find("\"", colon);
    if (open == null) return "";
    local close = text.find("\"", open + 1);
    if (close == null) return "";
    return text.slice(open + 1, close);
}

function OpenTTDBenchBridge::ExtractNumber(text, key) {
    local needle = "\"" + key + "\"";
    local at = text.find(needle);
    if (at == null) return null;
    local index = text.find(":", at + needle.len());
    if (index == null) return null;
    index = index + 1;
    local digits = "";
    while (index < text.len()) {
        local character = text[index];
        if (character == ' ') { index = index + 1; continue; }
        if ((character >= '0' && character <= '9') || character == '-') {
            digits = digits + character.tochar();
            index = index + 1;
            continue;
        }
        break;
    }
    if (digits == "") return null;
    return digits.tointeger();
}

function OpenTTDBenchBridge::ExtractBool(text, key) {
    local needle = "\"" + key + "\"";
    local at = text.find(needle);
    if (at == null) return null;
    local colon = text.find(":", at + needle.len());
    if (colon == null) return null;
    local tail = text.slice(colon + 1, (colon + 8 < text.len()) ? colon + 8 : text.len());
    if (tail.find("true") != null) return 1;
    if (tail.find("false") != null) return 0;
    return null;
}

function OpenTTDBenchBridge::ParseBatch(text) {
    /* The Python side sends one action per element, so the batch is split on
     * top-level braces inside the "batch" array. */
    local batch = [];
    local at = text.find("\"batch\"");
    if (at == null) return batch;
    local index = text.find("[", at);
    if (index == null) return batch;

    local depth = 0;
    local start = -1;
    while (index < text.len()) {
        local character = text[index];
        if (character == '{') {
            if (depth == 0) start = index;
            depth = depth + 1;
        } else if (character == '}') {
            depth = depth - 1;
            if (depth == 0 && start >= 0) {
                batch.push(ParseAction(text.slice(start, index + 1)));
                start = -1;
            }
        } else if (character == ']' && depth == 0) {
            break;
        }
        index = index + 1;
    }
    return batch;
}

function OpenTTDBenchBridge::ParseAction(text) {
    local action = {};
    action.action <- ExtractString(text, "action");
    foreach (key in ["amount", "station_id", "vehicle_id", "engine_id", "count",
                     "platforms", "length"]) {
        local value = ExtractNumber(text, key);
        if (value != null) action[key] <- value;
    }
    foreach (key in ["name", "kind", "mode", "direction", "cargo", "size", "type"]) {
        local value = ExtractString(text, key);
        if (value != "") action[key] <- value;
    }
    foreach (key in ["running"]) {
        local value = ExtractBool(text, key);
        if (value != null) action[key] <- value;
    }
    foreach (key in ["from", "to", "tile", "towards"]) {
        local pair = ExtractPair(text, key);
        if (pair != null) action[key] <- pair;
    }
    local orders = ParseOrders(text);
    if (orders != null) action.orders <- orders;
    return action;
}

function OpenTTDBenchBridge::ParseOrders(text) {
    /* Orders are the one nested structure in the action grammar, so they get their
     * own scan rather than being folded into the flat field extraction. */
    local at = text.find("\"orders\"");
    if (at == null) return null;
    local open = text.find("[", at);
    if (open == null) return null;

    local orders = [];
    local index = open;
    local depth = 0;
    local start = -1;
    while (index < text.len()) {
        local character = text[index];
        if (character == '{') {
            if (depth == 0) start = index;
            depth = depth + 1;
        } else if (character == '}') {
            depth = depth - 1;
            if (depth == 0 && start >= 0) {
                local body = text.slice(start, index + 1);
                local order = {};
                local station = ExtractNumber(body, "station_id");
                if (station != null) order.station_id <- station;
                order.flags <- OrderFlags(body);
                orders.push(order);
                start = -1;
            }
        } else if (character == ']' && depth == 0) {
            break;
        }
        index = index + 1;
    }
    return orders;
}

/* The order's "flags" list, as the bit set GSOrder wants.
 *
 * Only the flags array is searched, not the whole order: "LOAD_ANY" appears inside
 * a station named "Loaddon Anyworth" as readily as inside a flag, and a schedule
 * that quietly acquires a flag nobody asked for is worse than one that errors. */
function OpenTTDBenchBridge::OrderFlags(body) {
    local names = ExtractArrayBody(body, "flags");
    if (names == null) return GSOrder.OF_NONE;

    local flags = GSOrder.OF_NONE;
    if (names.find("LOAD_FULL") != null) flags = flags | GSOrder.OF_FULL_LOAD_ANY;
    if (names.find("NO_LOAD") != null) flags = flags | GSOrder.OF_NO_LOAD;
    /* "unload everything, take nothing" is two OpenTTD flags, not one. */
    if (names.find("UNLOAD_ALL") != null) {
        flags = flags | GSOrder.OF_UNLOAD | GSOrder.OF_NO_LOAD;
    }
    if (names.find("TRANSFER") != null) flags = flags | GSOrder.OF_TRANSFER;
    if (names.find("NO_UNLOAD") != null) flags = flags | GSOrder.OF_NO_UNLOAD;
    return flags;
}

function OpenTTDBenchBridge::ExtractArrayBody(text, key) {
    local needle = "\"" + key + "\"";
    local at = text.find(needle);
    if (at == null) return null;
    local open = text.find("[", at);
    if (open == null) return null;
    local close = text.find("]", open);
    if (close == null) return null;
    return text.slice(open + 1, close);
}

function OpenTTDBenchBridge::ExtractPair(text, key) {
    local needle = "\"" + key + "\"";
    local at = text.find(needle);
    if (at == null) return null;
    local open = text.find("[", at);
    if (open == null) return null;
    local close = text.find("]", open);
    if (close == null) return null;
    local body = text.slice(open + 1, close);
    local comma = body.find(",");
    if (comma == null) return null;
    return [
        body.slice(0, comma).tointeger(),
        body.slice(comma + 1).tointeger()
    ];
}

/* Savegame hooks. The bridge keeps no state worth persisting -- the benchmark's
 * own checkpoint is authoritative -- so these are intentionally minimal. */
function OpenTTDBenchBridge::Save() { return { version = 1 }; }
function OpenTTDBenchBridge::Load(version, data) { }
